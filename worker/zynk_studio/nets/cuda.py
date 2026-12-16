"""The real models. Loaded one tool step at a time and released after it, so the T4's memory stays free."""
import importlib
import math
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import logging

import numpy as np
import torch
import torch.nn.functional as F

from .. import finish
from . import trt as trtmod
from .prof import stage as _stage
from ..gpu import GpuOutOfMemory
from ..jobs import JobError
from .. import registry
from ..registry import fetch

UPSCALERS = {'x4plus': 'esrgan-x4plus', 'x2plus': 'esrgan-x2plus', 'anime': 'esrgan-anime', 'anime-x2': 'esrgan-anime-x2',
             'anime6b': 'esrgan-anime-6b', 'general': 'esrgan-general-x4v3', 'ultrasharp': 'ultrasharp', 'nmdk': 'nmdk'}
# Models whose Reduce noise is a blend with their denoising twin (Real-ESRGAN's dni), so no separate pass is needed.
NOISE_TWIN = {'general': 'esrgan-general-wdn-x4v3'}
TILE_PAD = 16
assert TILE_PAD == trtmod.PAD  # the TensorRT tiles overlap by the same amount the PyTorch tiles do
TRT_NOISE_STEPS = (0, 25, 50, 75, 100)  # Reduce noise settings that have an engine of their own (the blend is baked into the weights)
HEAVY_MODELS = ('esrgan-x4plus', 'esrgan-x2plus')  # the big residual nets: a lower whole-frame cap (see trt.profile_shapes)
# T4 (15 GB, no bf16/fp8): fp16 3B with part of the model swapped to RAM and tiled VAE. Tuned by the timing spike.
log = logging.getLogger('zynk_studio')
SEEDVR2_ARGS = ['--batch_size', '5', '--blocks_to_swap', '16', '--vae_encode_tiled', '--vae_decode_tiled', '--color_correction', 'lab']
# What the page calls a download while the first job waits for it. Deliberately generic: the Colab session never
# names the publisher weights it fetches (not in the job note, not in /api/status, not in the logs).
FETCH_LABEL = 'the model files'


def _oom(fn):
    def run(*a, **k):
        try:
            return fn(*a, **k)
        except torch.cuda.OutOfMemoryError:
            pass
        # Outside the except block, so the failed step's tensors are no longer held by the exception.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise GpuOutOfMemory()
    return run


class CudaNets:
    def __init__(self, cache: Path, device: str | None = None, use_trt: bool = True):
        self.cache = Path(cache)
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self._loaded: dict[str, object] = {}
        # cuDNN's benchmark mode is NOT turned on: on big tiles the very first frame pays a minutes-long autotuning stall,
        # which reads as 'it got slower'. Default heuristics are close enough at the sizes we run.
        self._out_ring: dict = {}
        self._pinned: dict = {}                    # one page-locked staging buffer per frame shape: uploads skip a copy
        self._use_trt = use_trt and self.device.type == 'cuda'
        self._trt_state = 'off' if not self._use_trt else 'starting'   # starting | ready | off
        self._trt_why = ''
        self._store: trtmod.EngineStore | None = None
        self._manifest: trtmod.Manifest | None = None
        self._accel = {'boost': 'torch', 'crisp': 'torch'}
        self._speedup: dict = {}
        self.prof = None                           # the bench sets a StageClock here; the worker never does
        self.report = None                         # tools.make_runner sets progress.busy here for a job
        self.warming: dict | None = None            # the background model warm-up, read by /api/status
        self._said: tuple = ()                    # the last thing reported, so a 1%-step download does not spam

    def _say(self, message: str) -> None:
        """Tells the page what a long, frame-less step is doing (a first-use model download, an install). Never raises."""
        if self.report is None or message == self._said:
            return
        self._said = message
        try:
            self.report(message)
        except Exception:
            pass

    def _fetch_progress(self, name: str):
        """The registry's on_progress hook: 'Downloading a model (34%)' on the job, throttled to whole percents."""
        last = {'pct': -5}

        def report(done: int, total: int) -> None:
            pct = int(100 * done / total) if total else 0
            if pct >= last['pct'] + 5 or pct >= 100:
                last['pct'] = pct
                self._say(f'Preparing {name} for the first time ({pct}% · {done // 2 ** 20} MB)')
        return report

    def _get(self, model_id: str):
        """The weight file, downloaded on first use with its progress shown on the job."""
        try:
            return fetch(model_id, self.cache, on_progress=self._fetch_progress(FETCH_LABEL))
        finally:
            self._say('')  # the download is over: stop saying 100% while the model loads and the pass starts

    def set_precision(self, quality: str) -> None:
        """'fast' runs the nets in fp16, 'best' in fp32 (CPU is always fp32). Switching drops the loaded nets so they reload."""
        dtype = torch.float16 if (quality == 'fast' and self.device.type == 'cuda') else torch.float32
        if dtype != self.dtype:
            self.dtype = dtype
            self._loaded.clear()
            if self.device.type == 'cuda':
                import gc
                gc.collect()
                torch.cuda.empty_cache()

    # --- helpers ---------------------------------------------------------
    def _to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        src = torch.from_numpy(np.ascontiguousarray(frame))
        if self.device.type == 'cuda':
            buf = self._pinned.get(src.shape)
            if buf is None:
                if len(self._pinned) > 4:
                    self._pinned.clear()
                with torch.inference_mode(False):  # a normal tensor: it is reused in and out of inference mode
                    buf = self._pinned[src.shape] = torch.empty(src.shape, dtype=src.dtype).pin_memory()
            buf.copy_(src)
            src = buf  # the copy below is synchronous, so the buffer is free again before the next frame
        return src.to(self.device).permute(2, 0, 1)[None].to(self.dtype) / 255

    @staticmethod
    def _to_frame(t: torch.Tensor) -> np.ndarray:
        # Scaled and rounded on the GPU, in the net's own precision, and only the 8-bit result crosses to the host.
        y = t[0].clamp(0, 1).mul(255).round().to(torch.uint8)
        return y.permute(1, 2, 0).contiguous().cpu().numpy()

    OUT_RING = 3  # frames in flight on the host: the writer is done with a frame before the next one is made

    def _to_frame_pinned(self, t: torch.Tensor) -> np.ndarray:
        """Like _to_frame, but the 8-bit frame lands in a reused page-locked buffer with one asynchronous copy (a pageable
        .cpu() goes through a hidden staging copy at a fraction of the bus speed). The array is only valid until OUT_RING
        more frames have been made, which is how frame_pass uses it (it writes each frame before asking for the next)."""
        y = t[0].clamp_(0, 1).mul_(255).round_().to(torch.uint8).permute(1, 2, 0).contiguous()
        if y.device.type != 'cuda':
            return y.numpy()
        ring = self._out_ring.get(tuple(y.shape))
        if ring is None:
            if len(self._out_ring) > 2:
                self._out_ring.clear()
            with torch.inference_mode(False):  # normal tensors: they are reused in and out of inference mode
                ring = self._out_ring[tuple(y.shape)] = [[torch.empty(y.shape, dtype=torch.uint8).pin_memory() for _ in range(self.OUT_RING)], 0]
        bufs, i = ring
        ring[1] = (i + 1) % self.OUT_RING
        buf = bufs[i]
        buf.copy_(y, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return buf.numpy()

    def _spandrel(self, model_id: str):
        if model_id not in self._loaded:
            self._say(f'Loading {FETCH_LABEL}')
            import spandrel
            m = spandrel.ModelLoader().load_from_file(str(self._get(model_id)))
            if self.dtype == torch.float16 and m.supports_half:
                m = m.to(self.device).eval().to(self.dtype)
                m.model.to(memory_format=torch.channels_last)  # fp16 convolutions use the T4's tensor cores this way
            else:
                m = m.to(self.device).eval()
            self._loaded[model_id] = m
            self._say('')
        return self._loaded[model_id]

    def _with_twin(self, model: str, noise: int):
        """The compact model blended with its denoising twin by the Reduce noise slider (Real-ESRGAN's dni)."""
        w = round(noise / 100, 2)
        key = f'{model}-dni-{w}'
        if key not in self._loaded:
            import copy
            base, twin = self._spandrel(UPSCALERS[model]), self._spandrel(NOISE_TWIN[model])
            mixed = copy.deepcopy(base)
            t = twin.model.state_dict()
            mixed.model.load_state_dict({k: (w * t[k].float() + (1 - w) * v.float()).to(v.dtype) for k, v in base.model.state_dict().items()})
            self._loaded[key] = mixed
        return self._loaded[key]

    def _tiled(self, model, x: torch.Tensor, scale: int, tile: int | None, call=None) -> torch.Tensor:
        dtype = next(model.model.parameters()).dtype
        x = x.to(dtype)
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        model = call or model
        if tile is None:
            return model(x)
        _, c, h, w = x.shape
        out = torch.zeros((1, c, h * scale, w * scale), device=x.device, dtype=dtype)
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                py0, px0, py1, px1 = max(0, y0 - TILE_PAD), max(0, x0 - TILE_PAD), min(h, y1 + TILE_PAD), min(w, x1 + TILE_PAD)
                piece = model(x[:, :, py0:py1, px0:px1])
                out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] = piece[
                    :, :, (y0 - py0) * scale:(y0 - py0 + y1 - y0) * scale, (x0 - px0) * scale:(x0 - px0 + x1 - x0) * scale]
        return out

    # --- NetProvider -----------------------------------------------------
    def upscaler(self, model: str, detail: int = 45, sharpen: int = 0, dehalo: int = 0, noise: int = 0):
        """Output at the model's own scale (run.scale). Sharpen and Dehalo are applied here, on the GPU, in the same pass;
        for the compact model Reduce noise is too (a blend with its denoising twin)."""
        net = self._with_twin(model, noise) if noise and model in NOISE_TWIN else self._spandrel(UPSCALERS[model])
        scale = int(net.scale)
        fast = {'fn': self._trt_upscale(model, noise, net, scale)}  # a TensorRT engine for this net, or None (PyTorch)
        keep = 0.6 + 0.4 * detail / 100  # how much of the model's detail to keep over a plain Lanczos-like resize
        amount = finish.sharpen_amount(sharpen)

        @_oom
        @torch.inference_mode()
        def run(frame, tile=None):
            with _stage(self.prof, 'up'):
                x = self._to_tensor(frame)
            with _stage(self.prof, 'net'):
                sr = self._engine_tiles(fast, x, scale)
                if sr is None:
                    sr = self._tiled(net, x, scale, tile)
                sr = sr.to(self.dtype)
            with _stage(self.prof, 'post'):
                if keep < 1:  # in place on the net's own output: no extra full-size tensors to write and read back
                    soft = F.interpolate(x, scale_factor=scale, mode='bicubic', align_corners=False)
                    out = finish.unsharp(sr.mul_(keep).add_(soft, alpha=1 - keep), amount, 1.0)
                else:
                    out = finish.unsharp(sr, amount, 1.0)
                if dehalo:
                    # The source's own 3x3 min/max (nearest-upscaled, so no resize ringing of its own) is the limit.
                    ref = F.interpolate(x, scale_factor=scale, mode='nearest')
                    out = finish.dehalo(out, ref, dehalo / 100, 2 * scale + 1)
            with _stage(self.prof, 'dl'):
                frame_out = self._to_frame_pinned(out)
            if self.prof is not None:
                self.prof.frame_done()
            return frame_out
        run.scale = scale
        return run

    # --- warm-up: the weights the default presets use, fetched in the background as soon as the worker is up -------------
    WARM = ('esrgan-x2plus', 'esrgan-general-x4v3', 'esrgan-general-wdn-x4v3', 'scunet', 'gfpgan-1.4',
            'face-detect', 'rife-4.26')
    WARM_THREADS = 3

    def warmup(self) -> None:
        """Downloads the weights a first job would otherwise wait for, three at a time, so that wait happens while the
        person is still reading the page. Progress goes to self.warming, which /api/status reports. Never raises."""
        try:
            on_disk = [m for m in self.WARM if registry.have(m, self.cache)]
            pend = [m for m in self.WARM if m not in on_disk]
            if not pend:
                self.warming = None
                return
            total_bytes = sum(registry.size_of(m) for m in self.WARM)
            ready = sum(registry.size_of(m) for m in on_disk)
            self.warming = {'done': len(on_disk), 'total': len(self.WARM), 'bytes': total_bytes,
                            'fetched': ready, 'pct': int(100 * ready / total_bytes) if total_bytes else 0,
                            'model': ''}
            seen: dict[str, int] = {}
            lock = threading.Lock()

            def one(model_id: str) -> None:
                def progress(done: int, total: int) -> None:
                    with lock:
                        w = self.warming
                        if not w:
                            return
                        prev = seen.get(model_id, 0)
                        seen[model_id] = done
                        w['fetched'] = min(w['bytes'], w.get('fetched', 0) + max(0, done - prev))
                        if w['bytes']:
                            w['pct'] = int(100 * w['fetched'] / w['bytes'])
                try:
                    fetch(model_id, self.cache, on_progress=progress)
                except Exception:
                    pass
                finally:
                    with lock:
                        w = self.warming
                        if w:
                            w['done'] = w.get('done', 0) + 1

            pending, running = list(pend), []
            while pending or running:
                while pending and len(running) < self.WARM_THREADS:
                    th = threading.Thread(target=one, args=(pending.pop(0),), daemon=True, name='zynk-warm')
                    th.start()
                    running.append(th)
                running = [th for th in running if th.is_alive()]
                time.sleep(0.2)
        except Exception:
            log.warning('the model warm-up stopped early', exc_info=True)
        finally:
            self.warming = None

    # --- TensorRT ----------------------------------------------------------
    def _trt_off(self, why: str) -> None:
        self._trt_state, self._trt_why = 'off', why
        log.warning('TensorRT is off: %s', why)

    def prepare_trt(self) -> None:
        """Once, in the background, when the worker starts: put the pinned TensorRT on this machine if the GPU can use it. Until it
        says 'ready' (or when anything here fails) every net runs on PyTorch, exactly as before."""
        if not self._use_trt:
            return
        try:
            if torch.cuda.get_device_capability(0) < (7, 5):
                return self._trt_off('This GPU is older than TensorRT supports.')
            try:
                trtmod.load_tensorrt()
            except trtmod.TrtError:
                ok, why = trtmod.install_runtime(self.cache, cuda_major=trtmod.cuda_major(torch.version.cuda))
                if not ok:
                    return self._trt_off(why)
                importlib.invalidate_caches()
                trtmod.load_tensorrt()
            ok, why = trtmod.install_exporter()
            if not ok:
                return self._trt_off(why)
            self._manifest = trtmod.load_manifest()
            self._store = trtmod.EngineStore(self.cache / 'engines', self._manifest, trtmod.detect_env())
            self._trt_state = 'ready'
        except Exception as e:
            self._trt_off(f'TensorRT is not available ({type(e).__name__}: {str(e)[:120]}), so PyTorch is used.')

    def _trt_upscale(self, model: str, noise: int, net, scale: int):
        """A loaded engine runner for this upscaler, or None. Reduce noise is baked into the compact model's weights, so only the
        settings in TRT_NOISE_STEPS have an engine; any other value runs on PyTorch (exactly the blend asked for)."""
        self._accel = {'boost': 'torch', 'crisp': 'torch'}
        self._speedup = {}
        if self._trt_state != 'ready' or self.dtype != torch.float16 or self._store is None:
            return None
        variant = ''
        if model in NOISE_TWIN and noise:
            if noise not in TRT_NOISE_STEPS:
                return None
            variant = f'dni{noise}'
        model_id = UPSCALERS[model]
        key = f'trt:{model_id}:{variant}'
        if key not in self._loaded:
            self._loaded[key] = self._engine_runner(model_id, variant, net, scale) or False
        runner = self._loaded[key] or None
        if runner is not None:
            self._accel = {'boost': 'tensorrt', 'crisp': 'tensorrt'}
            gain = self._manifest.speedup(model_id) if self._manifest else None
            self._speedup = {'boost': gain, 'crisp': gain} if gain else {}
        return runner

    def _engine_runner(self, model_id: str, variant: str, net, scale: int):
        """A whole-frame (dynamic shape) engine first: it runs a frame in one call with no repeated overlap pixels. If that cannot
        be built or loaded or does not agree with PyTorch, the fixed 512 tile engine; if that fails too, None (PyTorch)."""
        heavy = model_id in HEAVY_MODELS
        module = net.model
        for dynamic in (True, False):
            suffix = 'dyn' if dynamic else ''
            tag = f'{variant}-{suffix}'.strip('-')
            runner = self._load_engine(model_id, tag, module, scale, dynamic, heavy)
            if runner is not None:
                runner.tag = tag  # which engine file this is (the bench exports exactly that one)
                return runner
        return None

    def _load_engine(self, model_id: str, tag: str, module, scale: int, dynamic: bool, heavy: bool):
        store = self._store

        def build(part, progress):
            import tempfile
            with tempfile.TemporaryDirectory(dir=str(self.cache)) as d:
                onnx = Path(d) / 'net.onnx'
                trtmod.export_onnx(module, onnx, dynamic_hw=dynamic)
                trtmod.build_engine(onnx, part, progress, profile=trtmod.profile_shapes(heavy) if dynamic else None)
        path = store.get(model_id, build, tag)
        if path is None:
            log.warning('TensorRT (%s) is not used for %s: %s', 'whole frame' if dynamic else 'tiles', model_id, store.reason)
            return None
        try:
            runner = trtmod.TrtRunner(path, tile=None, dynamic=True) if dynamic else trtmod.TrtRunner(path)
            if runner.scale != scale:
                raise trtmod.TrtError('The engine has the wrong scale.')
            if not self._engine_agrees(runner, module):
                raise trtmod.TrtError('The engine does not match PyTorch closely enough.')
            return runner
        except Exception as e:
            store.failed.add(f'{model_id}:{tag}')
            store.reason = str(e) or type(e).__name__
            path.unlink(missing_ok=True)  # never trusted again
            log.warning('TensorRT is not used for %s: %s', model_id, store.reason)
            return None

    def _engine_agrees(self, runner, module) -> bool:
        """Smooth, textured test pictures through the engine and through PyTorch: they must agree to MIN_PSNR_DB. A whole-frame
        engine is tried at a tile-sized square and at an odd rectangle, so its dynamic shapes are checked too."""
        t = trtmod.TILE
        shapes = [(t, t), (264, 376)] if getattr(runner, 'dynamic', False) else [(t, t)]
        g = torch.Generator().manual_seed(7)

        def u8(y):
            return (y[0].float().clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        for h, w in shapes:
            ramp_y, ramp_x = torch.linspace(0, 1, h), torch.linspace(0, 1, w)
            x = (0.5 * ramp_y.view(1, 1, h, 1) + 0.3 * ramp_x.view(1, 1, 1, w) + 0.2 * torch.rand(1, 3, h, w, generator=g)).clamp(0, 1)
            x = x.expand(1, 3, h, w).contiguous().to(self.device, torch.float16)
            with torch.inference_mode():
                a = u8(runner(x))
                b = u8(module(x.contiguous(memory_format=torch.channels_last)))
            if trtmod.psnr(a, b) < trtmod.MIN_PSNR_DB:
                return False
        return True

    def _engine_tiles(self, fast: dict, x, scale: int):
        """The upscaled frame from the engine, or None to use PyTorch. A failure turns the engine off for the rest of the pass."""
        fn = fast['fn']
        if fn is None:
            return None
        try:
            pad_fn = lambda a, p: F.pad(a, p, mode='replicate')  # noqa: E731
            empty_fn = lambda shape: torch.empty(shape, dtype=torch.float16, device=x.device)  # noqa: E731
            x16 = x.to(torch.float16)
            if getattr(fn, 'dynamic', False):
                return trtmod.run_frame(x16, fn, scale, fn.max_hw, trtmod.TILE, trtmod.PAD, pad_fn, empty_fn)
            return trtmod.run_fixed_tiles(x16, fn, scale, trtmod.TILE, trtmod.PAD, pad_fn, empty_fn)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            fast['fn'] = None
            self._accel = {'boost': 'torch', 'crisp': 'torch'}
            if self._store is not None:
                self._store.reason = f'The engine failed while running ({type(e).__name__}).'
            log.warning('TensorRT stopped for this pass: %s', e)
            return None

    def accel_status(self) -> dict:
        """What /api/status tells the page: the path each tool is on, an engine being built right now, and measured speedups."""
        return {'accel': {**self._accel, 'glide': 'torch'}, 'tuning': self._store.tuning if self._store else None, 'speedup': dict(self._speedup)}

    def cleaner(self, compression: int = 0, noise: int = 0, deblur: int = 0):
        """At the source size: FBCNN (the slider sets its quality factor), then SCUNet and NAFNet blended by their sliders."""
        fb = self._spandrel('fbcnn-color') if compression else None
        sc = self._spandrel('scunet') if noise else None
        nf = self._spandrel('nafnet-reds') if deblur else None
        qf = 1 - (90 - 0.85 * compression) / 100  # FBCNN takes 1 - QF/100: 100 on the slider means QF 5, the strongest

        @_oom
        @torch.inference_mode()
        def run(frame, tile=None):
            if not (fb or sc or nf):
                return frame
            x = self._to_tensor(frame)
            if fb:
                q = torch.tensor([[qf]], device=self.device, dtype=next(fb.model.parameters()).dtype)
                x = self._tiled(fb, x, 1, tile, call=lambda t: fb.model(t, q)[0]).to(self.dtype).clamp(0, 1)
            if sc:
                x = finish.blend(x, self._tiled(sc, x, 1, tile).to(self.dtype), noise / 100)
            if nf:
                x = finish.blend(x, self._tiled(nf, x, 1, tile).to(self.dtype), deblur / 100)
            return self._to_frame(x)
        return run

    def finisher(self, sharpen: int = 0, dehalo: int = 0):
        """Sharpen and Dehalo on their own, for frames that are not upscaled."""
        amount = finish.sharpen_amount(sharpen)

        @_oom
        @torch.inference_mode()
        def run(frame):
            if amount <= 0 and dehalo <= 0:
                return frame
            x = self._to_tensor(frame)
            return self._to_frame(finish.dehalo(finish.unsharp(x, amount, 1.0), x, dehalo / 100, 3))
        return run

    def face_fixer(self, weight: float):
        net = self._spandrel('gfpgan-1.4')
        helper = self._face_helper()

        @_oom
        @torch.inference_mode()
        def run(frame):
            bgr = np.ascontiguousarray(frame[:, :, ::-1])
            helper.clean_all()
            helper.read_image(bgr)
            helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
            if not helper.all_landmarks_5:
                return frame
            helper.align_warp_face()
            for crop in helper.cropped_faces:
                x = self._to_tensor(crop[:, :, ::-1])
                out = net(x.to(next(net.model.parameters()).dtype)).to(self.dtype)
                mixed = self._to_frame(x + (out - x) * weight)
                helper.add_restored_face(mixed[:, :, ::-1])
            helper.get_inverse_affine(None)
            return np.ascontiguousarray(helper.paste_faces_to_input_image()[:, :, ::-1])
        return run

    def _face_helper(self):
        if 'face-helper' not in self._loaded:
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper
            root = self.cache / 'facexlib'
            root.mkdir(parents=True, exist_ok=True)
            # facexlib 0.3 looks in model_rootpath/<original name> and downloads (unverified) when missing:
            # put our hash-checked copies exactly there.
            for model_id, name in (('face-detect', 'detection_Resnet50_Final.pth'),):
                dest = root / name
                if not dest.exists():
                    shutil.copyfile(self._get(model_id), dest)
            self._loaded['face-helper'] = FaceRestoreHelper(1, face_size=512, det_model='retinaface_resnet50', save_ext='png',
                                                           use_parse=False, device=self.device, model_rootpath=str(root))
        return self._loaded['face-helper']

    def interpolator(self, model: str):
        return self._rife() if model in ('rife', 'apollo') else self._film()

    def _rife(self):
        if 'rife' not in self._loaded:
            from safetensors.torch import load_file
            from .rife_arch import IFNet
            sd = {re.sub(r'^blocks\.(\d+)\.', r'block\1.', k): v for k, v in load_file(str(self._get('rife-4.26'))).items()}
            net = IFNet()
            net.load_state_dict(sd, strict=True)
            self._loaded['rife'] = net.to(self.device).eval().to(self.dtype)
        net = self._loaded['rife']
        grids: dict = {}

        @_oom
        @torch.inference_mode()
        def run(a, b, t):
            h, w = a.shape[:2]
            pw, ph = math.ceil(w / 64) * 64, math.ceil(h / 64) * 64
            if (pw, ph) not in grids:
                div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], device=self.device)
                gx = torch.linspace(-1.0, 1.0, pw, device=self.device).view(1, 1, 1, pw).expand(-1, -1, ph, -1)
                gy = torch.linspace(-1.0, 1.0, ph, device=self.device).view(1, 1, ph, 1).expand(-1, -1, -1, pw)
                grids[(pw, ph)] = (div, torch.cat([gx, gy], 1))
            div, grid = grids[(pw, ph)]
            x0 = F.pad(self._to_tensor(a), (0, pw - w, 0, ph - h))
            x1 = F.pad(self._to_tensor(b), (0, pw - w, 0, ph - h))
            ts = torch.full((1, 1, ph, pw), float(t), dtype=self.dtype, device=self.device)
            out = net(x0, x1, ts, div, grid, net.encode(x0), net.encode(x1))
            return self._to_frame(out[:, :, :h, :w])
        return run

    def _film(self):
        if 'film' not in self._loaded:
            m = torch.jit.load(str(self._get('film')), map_location=self.device).eval()
            self._loaded['film'] = m if self.dtype == torch.float16 else m.float()
        net = self._loaded['film']

        @_oom
        @torch.inference_mode()
        def run(a, b, t):
            h, w = a.shape[:2]
            pw, ph = math.ceil(w / 64) * 64, math.ceil(h / 64) * 64
            x0 = F.pad(self._to_tensor(a), (0, pw - w, 0, ph - h))
            x1 = F.pad(self._to_tensor(b), (0, pw - w, 0, ph - h))
            dt = torch.full((1, 1), float(t), dtype=self.dtype, device=self.device)
            return self._to_frame(net(x0, x1, dt)[:, :, :h, :w])
        return run

    def video_restorer(self):
        """SeedVR2-3B through numz's Apache-2.0 CLI (pinned commit), in its own process so its memory is freed after."""
        code = self._seedvr2_code()
        model_dir = self.cache / 'seedvr2-models'
        model_dir.mkdir(exist_ok=True)
        for model_id, name in (('seedvr2-3b', 'seedvr2_ema_3b_fp16.safetensors'), ('seedvr2-vae', 'ema_vae_fp16.safetensors')):
            link = model_dir / name
            if not link.exists():
                link.hardlink_to(self._get(model_id))  # the CLI finds models by these names; no copy of 7 GB

        def run(src, dst, short_side, cancelled):
            log = Path(dst).with_suffix('.log')
            cmd = [sys.executable, str(code / 'inference_cli.py'), str(src), '--output', str(dst), '--output_format', 'mp4',
                   '--video_backend', 'ffmpeg', '--model_dir', str(model_dir), '--dit_model', 'seedvr2_ema_3b_fp16.safetensors',
                   '--resolution', str(short_side), *SEEDVR2_ARGS]
            with log.open('wb') as out:
                p = subprocess.Popen(cmd, cwd=str(code), stdout=out, stderr=subprocess.STDOUT)
                started = time.monotonic()
                while p.poll() is None:
                    if cancelled():
                        p.kill()
                        p.wait()
                        return None
                    spent = time.monotonic() - started
                    self._say(f'Best is restoring this clip on your GPU: {int(spent)} s')
                    time.sleep(2)
            text = log.read_text(errors='replace')
            log.unlink(missing_ok=True)
            if p.returncode != 0 or not Path(dst).exists():
                if 'out of memory' in text.lower():
                    raise JobError('Not enough GPU memory for Best at this size. Try 1080p, or use Fast.')
                raise JobError('Best could not finish this video. Try Fast.')
            return Path(dst)
        return run

    def _seedvr2_code(self) -> Path:
        dest = self.cache / 'seedvr2-code'
        if (dest / '.ready').exists():
            return dest
        # Unpack and install into a staging folder; only a finished install is moved into place and marked
        # ready, so a failed pip run is simply tried again next time.
        staging = self.cache / 'seedvr2-code.part'
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(dest, ignore_errors=True)
        staging.mkdir()
        with tarfile.open(self._get('seedvr2-code')) as tar:
            root = tar.getmembers()[0].name.split('/')[0]
            tar.extractall(staging, filter='data')
        code = staging / root
        self._say('Preparing Best: a one-time setup on this session (a few minutes)')
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(code / 'requirements.txt')],
                           capture_output=True, text=True)
        if r.returncode != 0:
            shutil.rmtree(staging, ignore_errors=True)
            raise JobError('Best could not be set up on this session. Use Fast, which needs no extra parts.')
        code.rename(dest)
        shutil.rmtree(staging, ignore_errors=True)
        (dest / '.ready').write_text('ok')
        return dest

    def release(self) -> None:
        self._loaded.clear()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
