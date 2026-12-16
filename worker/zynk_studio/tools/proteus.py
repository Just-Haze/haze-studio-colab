"""Proteus 4 / Iris 3 (2x) — the decrypted Topaz ONNX upscalers on ONNX Runtime (CUDA in Colab).

Each frame is tiled into 256x352 blocks (64 px overlap, triangle-blended) with per-tile temporal state
(lr_prev / lr_curr / hr_prev); a scene cut clears the state. Both models write 512x704 per tile (2x) and share
the same five-input interface; only the weights differ."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..jobs import JobError
from ..settings import proteus_input_cap
from .common import frame_pass, read_step, run_tool, save_step
from .onnx_common import blend_window, pad_to_tile, sessions, tile_starts

TH, TW = 256, 352         # model input tile
SH, SW = TH * 2, TW * 2   # 2x output tile
OVERLAP = 64              # tile overlap in source pixels (blended)
SCENE_DIFF = 0.08         # temporal-memory reset threshold on scene cuts (0..1 mean pixel diff)
DEFAULTS = [0.0, 0.5, 0.5, 0.5, 0.5, 0.5]  # preBlur, noise, details, halo, sharpen, compression


def tile_count(w: int, h: int) -> int:
    return len(tile_starts(max(h, TH), TH, OVERLAP)) * len(tile_starts(max(w, TW), TW, OVERLAP))


class ProteusUpscaler:
    """Callable frame -> 2x frame. Keeps tile state between frames of the same size."""

    def __init__(self, sess, params):
        self.sessions = sess if isinstance(sess, (list, tuple)) else [sess]
        self.params = np.array(params, dtype=np.float16).reshape(1, 6, 1, 1)
        # The model's own gate triggers when Mean(Abs(lr_flow)) > threshold; we disable it (100) and reset on scene cuts.
        self.gate = np.full((1, 1, 1, 1), 100.0, dtype=np.float16)
        self.weight = blend_window(TH, TW, 2)
        self.state_lr: dict = {}
        self.state_hr: dict = {}
        self._layout_key = None
        self._prev = None
        self._acc = None
        self._wsum = None

    def _layout(self, h: int, w: int):
        key = (h, w)
        if self._layout_key != key:
            hp, wp = max(h, TH), max(w, TW)
            ys = tile_starts(hp, TH, OVERLAP)
            xs = tile_starts(wp, TW, OVERLAP)
            self._layout_key = key
            self._grid = (hp, wp, ys, xs)
            self._acc = np.zeros((hp * 2, wp * 2, 3), dtype=np.float32)
            self._wsum = np.zeros((hp * 2, wp * 2, 1), dtype=np.float32)
            self.state_lr.clear()
            self.state_hr.clear()
            self._prev = None
        return self._grid

    def __call__(self, frame: np.ndarray, cancelled=None) -> np.ndarray:
        h, w = frame.shape[:2]
        hp, wp, ys, xs = self._layout(h, w)
        small = frame.astype(np.float32) * (1.0 / 255.0)
        if self._prev is not None and float(np.abs(small - self._prev).mean()) > SCENE_DIFF:
            self.state_lr.clear()   # scene cut: forget BOTH previous low-res and high-res tiles
            self.state_hr.clear()
        self._prev = small
        padded, _, _ = pad_to_tile(small, TH, TW)
        tasks = []
        for y0 in ys:
            for x0 in xs:
                if cancelled is not None and cancelled():
                    from .common import Cancelled
                    raise Cancelled()
                lr = padded[y0:y0 + TH, x0:x0 + TW][None].astype(np.float16)
                key = (y0, x0)
                if key not in self.state_lr or key not in self.state_hr:
                    self.state_lr[key] = lr
                    self.state_hr[key] = np.zeros((1, SH, SW, 3), dtype=np.float16)
                tasks.append((key, lr))
        n = len(self.sessions)

        def work(item):
            idx, (key, lr) = item
            y = self.sessions[idx % n].run(None, {
                'lr_prev': self.state_lr[key],
                'lr_curr': lr,
                'params': self.params,
                'hr_prev': self.state_hr[key],
                'scene_change_threshold': self.gate,
            })[0]
            return key, lr, y

        # Inference runs on several ONNX sessions at once; blending stays on this thread (tiles overlap).
        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(work, list(enumerate(tasks))))
        acc, wsum = self._acc, self._wsum
        acc.fill(0.0)
        wsum.fill(0.0)
        for key, lr, y in results:
            y0, x0 = key
            self.state_lr[key] = lr
            self.state_hr[key] = y.astype(np.float16)
            yi = np.clip(y[0].astype(np.float32), 0.0, 1.0)
            acc[y0 * 2:y0 * 2 + SH, x0 * 2:x0 * 2 + SW] += yi * self.weight
            wsum[y0 * 2:y0 * 2 + SH, x0 * 2:x0 * 2 + SW] += self.weight
        out = acc[:h * 2, :w * 2] / np.maximum(wsum[:h * 2, :w * 2], 1e-6)
        return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _params(s) -> list[float]:
    vals = [s.preblur / 100.0, s.noise / 100.0, s.details / 100.0, s.halo / 100.0, s.sharpen / 100.0, s.compression / 100.0]
    return vals


def run_proteus(job, progress, nets):
    s = job.settings

    def body(ws):
        info = read_step(job, progress)
        if info.image:
            raise JobError('Proteus works on videos.')
        key = s.model  # 'proteus' | 'iris'
        title = 'Proteus 4' if key == 'proteus' else 'Iris 3'
        progress.busy(f'Preparing the {title} model…')
        sess = sessions(nets.cache, key, progress)
        progress.busy('')
        provider = ', '.join(sess[0].get_providers()) if sess else 'none'
        progress.note(f'{title} loaded on {provider} · {len(sess)} ONNX sessions')
        upscaler = ProteusUpscaler(sess, _params(s))
        final = (info.w * 2, info.h * 2)
        read_size = None
        cap = proteus_input_cap(getattr(s, 'speed', 'fast'))
        if cap and min(info.w, info.h) > cap:
            f = cap / min(info.w, info.h)
            read_size = (max(2, round(info.w * f) // 2 * 2), max(2, round(info.h * f) // 2 * 2))
            progress.note(f'Prepared at {min(read_size)}p for speed, then enlarged to {min(final)}p. '
                          'Pick Quality for full-detail 2×.')
        video = frame_pass(job.input, ws.tmp(), info, progress, 'Upscaling',
                           lambda frame: upscaler(frame, lambda: progress.cancelled),
                           read_size=read_size, out_size=final, last=True, export=s.export)
        return save_step(ws, video, job, progress, s.export)

    return run_tool(job, progress, body)
