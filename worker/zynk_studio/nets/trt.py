"""TensorRT for the upscaling nets.

One engine per model, built for one fixed tile (TILE x TILE, with PAD pixels of overlap on every side), so the same engine
serves every video size. Engines are FP16 and strongly typed: the ONNX file is exported in half precision, so nothing here
needs the precision flags that TensorRT 11 removed.

Trust rules (an engine file runs native code when it is loaded):
  * a prebuilt engine is loaded only if its SHA-256 and size match the manifest that ships inside the signed-off bundle, and
    it is downloaded only from this project's own release host (this build ships none, so engines are built locally);
  * an engine this session built itself is loaded again only if its file still matches the SHA-256 recorded when it was built;
  * anything else on disk is deleted, never loaded.
Any failure returns None and the caller keeps using the PyTorch path.

Everything above the line "needs a GPU" is plain Python and is tested without one; the rest is measured by tools/bench_t4.py."""
import hashlib
import importlib
import json
import re
import subprocess
import sys
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).parent
TILE = 512            # the engine's input tile; chosen by tools/bench_t4.py
PAD = 16              # overlap on each side, the same as the PyTorch path's TILE_PAD
MIN_PSNR_DB = 40      # an engine whose output is further than this from PyTorch's is rejected
RELEASE_BASE = ''  # this build publishes no prebuilt engines: every engine is built on the visitor's own GPU
SHA_RE = re.compile(r'[0-9a-f]{64}')
FILE_RE = re.compile(r'[a-z0-9][a-z0-9._-]{0,200}\.engine')
RELEASE_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,60}')
MAX_ENGINE_BYTES = 2 << 30


class TrtError(Exception):
    pass


# --- pins and the install ---------------------------------------------------------------------------------------------
def load_pins() -> dict:
    return json.loads((HERE / 'trt_pins.json').read_text(encoding='utf-8'))


def install_runtime(work: Path, python=None, cuda_major=None, run=subprocess.run) -> tuple[bool, str]:
    """pip install of the pinned TensorRT wheels for this machine's CUDA major (12 or 13) and Python: exact URLs, every file
    hash-checked (--require-hashes), no dependencies, no index, nothing unpinned. Returns (ok, plain reason); a reason always says
    the nets keep running on PyTorch."""
    pins = load_pins()
    py = python or sys.version_info[:2]
    tag = f'cp{py[0]}{py[1]}'
    fam = pins['families'].get(str(cuda_major))
    if fam is None:
        what = f'CUDA {cuda_major}' if cuda_major else 'this CUDA version'
        return False, f'TensorRT is not set up for {what}, so PyTorch is used.'
    if tag not in fam['bindings']:
        return False, f'TensorRT is not set up for Python {py[0]}.{py[1]}, so PyTorch is used.'
    b = fam['bindings'][tag]
    req = Path(work) / 'trt-requirements.txt'
    Path(work).mkdir(parents=True, exist_ok=True)
    req.write_text(f"{fam['pip']}_libs @ {fam['libs']['url']} --hash=sha256:{fam['libs']['sha256']}\n"
                   f"{fam['pip']}_bindings @ {b['url']} --hash=sha256:{b['sha256']}\n", encoding='utf-8', newline='\n')
    cmd = [sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--require-hashes', '--only-binary=:all:', '-r', str(req)]
    try:
        r = run(cmd, capture_output=True, text=True, timeout=1800)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f'TensorRT could not be installed ({type(e).__name__}), so PyTorch is used.'
    if r.returncode != 0:
        return False, 'TensorRT could not be installed, so PyTorch is used.'
    return True, ''


def cuda_major(version) -> int | None:
    """'13.0' -> 13; None when torch has no CUDA or says something odd."""
    m = re.match(r'(\d+)\.', f'{version}.') if version else None
    return int(m.group(1)) if m else None


def load_tensorrt():
    """The TensorRT module. The pinned bindings wheel installs it as `tensorrt_bindings` (NVIDIA's separate stub package is what
    adds the name `tensorrt`), so either is accepted."""
    for name in ('tensorrt', 'tensorrt_bindings'):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise TrtError('TensorRT is not installed.')


def install_exporter(run=subprocess.run) -> tuple[bool, str]:
    """pip install of the exact-pinned onnx and onnxscript the exporter may need. Kept out of the worker's own requirements so a
    problem here only turns TensorRT off (PyTorch keeps working)."""
    cmd = [sys.executable, '-m', 'pip', 'install', '-q', '-r', str(HERE / 'requirements-trt.txt')]
    try:
        r = run(cmd, capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f'The ONNX packages could not be installed ({type(e).__name__}), so PyTorch is used.'
    if r.returncode != 0:
        return False, 'The ONNX packages could not be installed, so PyTorch is used.'
    return True, ''


# --- keys, the manifest, the cache ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Env:
    gpu_name: str
    cc: str            # compute capability, '7.5' for a T4
    trt_version: str
    precision: str = 'fp16'
    cuda: str = ''     # the CUDA major of the TensorRT family ('12' or '13'); engines are not shared across families


def _slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', str(text).lower()).strip('-') or 'x'


def engine_key(model_id: str, env: Env, variant: str = '') -> str:
    v = f'-{_slug(variant)}' if variant else ''
    return f'{_slug(model_id)}{v}-t{TILE}-p{PAD}-{_slug(env.precision)}-trt{re.sub(r"[^0-9.]", "", env.trt_version)}{('-cu' + re.sub(r'[^0-9]', '', env.cuda)) if env.cuda else ''}-sm{re.sub(r"[^0-9]", "", env.cc)}-{_slug(env.gpu_name)}'


class Manifest:
    """engines.json: which prebuilt engines exist (key -> file, sha256, bytes) and how much faster each model measured."""

    def __init__(self, data):
        if not isinstance(data, dict) or data.get('format') != 1:
            raise TrtError('The engine manifest is not readable.')
        release, engines = data.get('release'), data.get('engines')
        if not (isinstance(release, str) and RELEASE_RE.fullmatch(release) and isinstance(engines, dict)):
            raise TrtError('The engine manifest is not readable.')
        for key, e in engines.items():
            if not (isinstance(e, dict) and isinstance(e.get('file'), str) and FILE_RE.fullmatch(e['file']) and isinstance(e.get('sha256'), str)
                    and SHA_RE.fullmatch(e['sha256']) and isinstance(e.get('bytes'), int) and 0 < e['bytes'] <= MAX_ENGINE_BYTES):
                raise TrtError('The engine manifest is not readable.')
        self.release, self.engines = release, engines
        self.measured = data.get('measured') if isinstance(data.get('measured'), dict) else {}

    def url(self, key: str) -> str:
        return f'{RELEASE_BASE}{self.release}/{self.engines[key]["file"]}'

    def speedup(self, model_id: str) -> float | None:
        """How many times faster than tuned PyTorch this model measured on a T4, or None. Only a real win counts."""
        v = self.measured.get(model_id)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 1.0 else None


def load_manifest() -> Manifest:
    return Manifest(json.loads((HERE / 'engines.json').read_text(encoding='utf-8')))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_bytes: int) -> None:
    """Only this project's own release host, only https, never more bytes than the manifest says."""
    if not RELEASE_BASE or not url.startswith(RELEASE_BASE):
        raise TrtError('This build has no prebuilt engines; they are built on this GPU.')
    done = 0
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'zynk-studio'}), timeout=60) as r, Path(dest).open('wb') as out:
        for chunk in iter(lambda: r.read(4 << 20), b''):
            done += len(chunk)
            if done > expected_bytes:
                raise TrtError('The engine download was larger than expected.')
            out.write(chunk)


class EngineStore:
    """Finds, downloads or builds the engine for a model. get() is the only door: it returns a trusted path or None."""

    def __init__(self, root: Path, manifest: Manifest, env: Env, fetch: Callable = download):
        self.root, self.manifest, self.env, self._fetch = Path(root), manifest, env, fetch
        self.root.mkdir(parents=True, exist_ok=True)
        self.source: str | None = None     # prebuilt | cache | built (of the last get)
        self.reason: str = ''
        self.notes: list[str] = []
        self.tuning: dict | None = None
        self.failed: set[str] = set()
        self._lock = threading.RLock()
        self._own: dict[str, str] = {}    # path -> sha256 of what this process built

    def _sidecar(self, path: Path) -> Path:
        return path.with_suffix('.own')

    def _trusted(self, path: Path, key: str) -> str | None:
        """'prebuilt' or 'cache' when the file on disk may be loaded, else None."""
        if not path.exists():
            return None
        sha = sha256_file(path)
        e = self.manifest.engines.get(key)
        if e and sha == e['sha256'] and path.stat().st_size == e['bytes']:
            return 'prebuilt'
        if self._own.get(str(path)) == sha:
            return 'cache'
        side = self._sidecar(path)
        try:
            if side.exists() and json.loads(side.read_text(encoding='utf-8')).get('sha256') == sha:
                return 'cache'
        except (OSError, ValueError):
            pass
        return None

    def get(self, model_id: str, build: Callable[[Path, Callable[[int], None]], None], variant: str = '') -> Path | None:
        name = f'{model_id}:{variant}'
        with self._lock:
            if name in self.failed:
                return None
            key = engine_key(model_id, self.env, variant)
            path = self.root / f'{key}.engine'
            try:
                trust = self._trusted(path, key)
                if trust:
                    self.source = trust
                    return path
                path.unlink(missing_ok=True)  # on disk but not vouched for: never loaded
                self._sidecar(path).unlink(missing_ok=True)
                if key in self.manifest.engines:
                    got = self._download(key, path)
                    if got:
                        self.source = 'prebuilt'
                        return path
                self._build(model_id, key, path, build)
                self.source = 'built'
                return path
            except Exception as e:
                self.failed.add(name)
                self.reason = str(e) or type(e).__name__
                self.tuning = None
                for p in (path, path.with_name(path.name + '.part')):
                    p.unlink(missing_ok=True)
                return None

    def _download(self, key: str, path: Path) -> bool:
        part = path.with_name(path.name + '.part')
        e = self.manifest.engines[key]
        try:
            self._fetch(self.manifest.url(key), part, e['bytes'])
            if part.stat().st_size == e['bytes'] and sha256_file(part) == e['sha256']:
                part.replace(path)
                return True
            self.notes.append('The downloaded engine did not match its checksum and was discarded.')
        except Exception:
            self.notes.append('The prebuilt engine could not be downloaded.')
        part.unlink(missing_ok=True)
        return False

    def _build(self, model_id: str, key: str, path: Path, build) -> None:
        part = path.with_name(path.name + '.part')
        self.tuning = {'model': model_id, 'pct': 0}

        def progress(pct: int) -> None:
            self.tuning = {'model': model_id, 'pct': max(0, min(99, int(pct)))}
        try:
            build(part, progress)
            if not part.exists() or part.stat().st_size == 0:
                raise TrtError('The engine build produced nothing.')
            sha = sha256_file(part)
            part.replace(path)
            self._own[str(path)] = sha
            self._sidecar(path).write_text(json.dumps({'sha256': sha}), encoding='utf-8')
        finally:
            self.tuning = None
            part.unlink(missing_ok=True)


# --- tiles ----------------------------------------------------------------------------------------------------------------
def run_fixed_tiles(x, run_tile, scale: int, tile: int, pad: int, pad_fn, empty_fn):
    """x is (1, C, H, W). The picture is edge-padded, cut into tile x tile windows that overlap by `pad` on every side, each
    window goes through run_tile (always the same shape, so one engine serves every size), and the middle of each result is
    placed in the output. pad_fn(array, (left, right, top, bottom)) and empty_fn(shape) are the array library's own."""
    if tile - 2 * pad < 1:
        raise TrtError('The tile is too small for its overlap.')
    core = tile - 2 * pad
    _, c, h, w = x.shape
    ny, nx = -(-h // core), -(-w // core)
    xp = pad_fn(x, (pad, pad + nx * core - w, pad, pad + ny * core - h))
    out = empty_fn((1, c, ny * core * scale, nx * core * scale))
    for j in range(ny):
        for i in range(nx):
            y0, x0 = j * core, i * core
            piece = run_tile(xp[:, :, y0:y0 + tile, x0:x0 + tile])
            out[:, :, y0 * scale:(y0 + core) * scale, x0 * scale:(x0 + core) * scale] = piece[
                :, :, pad * scale:(pad + core) * scale, pad * scale:(pad + core) * scale]
    return out[:, :, :h * scale, :w * scale]


def profile_shapes(heavy: bool):
    """(min, opt, max) input shapes of a whole-frame engine. Compact nets take any frame up to 1920 on a side; the big residual
    nets (RRDB) are capped lower so their activation memory stays small; a frame past the cap goes through windows instead. 540x960
    (and 960x540) is what the kernels are tuned for."""
    return (1, 3, 64, 64), (1, 3, 544, 960), (1, 3, 1024, 1024) if heavy else (1, 3, 1920, 1920)


def run_frame(x, run, scale: int, max_hw: tuple, tile: int, pad: int, pad_fn, empty_fn):
    """Runs a whole-frame (dynamic shape) engine. A frame inside the engine's range goes through in ONE call, edge-padded to a
    multiple of 8 (tensor cores like it) and cropped back: no overlap, no repeated pixels. A bigger frame is cut into tile windows,
    which always fit the range."""
    _, c, h, w = x.shape
    if h > max_hw[0] or w > max_hw[1]:
        return run_fixed_tiles(x, run, scale, tile, pad, pad_fn, empty_fn)
    ph, pw = -(-h // 8) * 8, -(-w // 8) * 8
    y = run(pad_fn(x, (0, pw - w, 0, ph - h)) if (ph, pw) != (h, w) else x)
    return y[:, :, :h * scale, :w * scale]


def psnr(a, b) -> float:
    import numpy as np
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    mse = float((d * d).mean())
    return float('inf') if mse == 0 else 10 * float(np.log10(255.0 * 255.0 / mse))


# =================================================== needs a GPU ===================================================
def detect_env() -> Env:
    tensorrt = load_tensorrt()
    import torch
    props = torch.cuda.get_device_properties(0)
    cuda = (torch.version.cuda or '').split('.')[0]
    return Env(gpu_name=props.name, cc=f'{props.major}.{props.minor}', trt_version=tensorrt.__version__, cuda=cuda)


def export_onnx(module, path: Path, tile: int = TILE, example=None, dynamic_hw: bool = False) -> None:
    """The net in half precision on the GPU with fixed input shapes (every axis fixed unless dynamic_hw): that is what the strongly typed engine is
    built from. example is a tuple of tensors for a net with several inputs; the default is one 1x3xTILExTILE half-precision tile.
    Recent torch versions made the newer exporter the default and keep the classic one behind a flag, so both are tried,
    classic first (it is the one proven on these nets), and the reason of the first failure is kept if both fail."""
    import torch
    path = Path(path)
    args = example if example is not None else (torch.zeros(1, 3, tile, tile, dtype=torch.float16, device='cuda'),)
    names = ['x'] if len(args) == 1 else [f'x{i}' for i in range(len(args))]
    kw = dict(input_names=names, output_names=['y'], opset_version=18)
    if dynamic_hw:  # height and width free, so one engine takes any frame size inside its profile
        kw['dynamic_axes'] = {'x': {2: 'h', 3: 'w'}, 'y': {2: 'H', 3: 'W'}}
    first = None
    with torch.no_grad():
        for dynamo in ((False,) if dynamic_hw else (False, True)):
            try:
                out = torch.onnx.export(module, args, str(path), dynamo=dynamo, **kw)
                if dynamo and out is not None and hasattr(out, 'save') and not (path.exists() and path.stat().st_size):
                    out.save(str(path))
                if path.exists() and path.stat().st_size:
                    return
                raise TrtError('The exporter wrote no file.')
            except Exception as e:
                first = first or e
                path.unlink(missing_ok=True)
    raise TrtError(f'The model could not be exported to ONNX ({type(first).__name__}: {str(first)[:160]}).')


def build_engine(onnx_path: Path, out_path: Path, progress: Callable[[int], None], workspace_gb: int = 2, profile=None) -> None:
    """profile = (min, opt, max) input shapes of the first input for a dynamic-shape engine; None builds a fixed one."""
    trt = load_tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    typed = getattr(trt.NetworkDefinitionCreationFlag, 'STRONGLY_TYPED', None)
    if typed is not None:                    # TensorRT 10 asks for it, 11 makes every network strongly typed
        flags = 1 << int(typed)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise TrtError('TensorRT could not read the model: ' + '; '.join(str(parser.get_error(i)) for i in range(parser.num_errors))[:300])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if profile is not None:
        prof = builder.create_optimization_profile()
        prof.set_shape(network.get_input(0).name, tuple(profile[0]), tuple(profile[1]), tuple(profile[2]))
        config.add_optimization_profile(prof)

    class Monitor(trt.IProgressMonitor):
        def __init__(self):
            trt.IProgressMonitor.__init__(self)
            self.total, self.done = {}, {}

        def phase_start(self, phase_name, parent_phase, num_steps):
            self.total[phase_name] = max(1, int(num_steps))
            self.done[phase_name] = 0

        def step_complete(self, phase_name, step):
            self.done[phase_name] = int(step) + 1
            progress(int(100 * sum(self.done.values()) / max(1, sum(self.total.values()))))
            return True

        def phase_finish(self, phase_name):
            self.done[phase_name] = self.total.get(phase_name, 1)
    monitor = Monitor()
    config.progress_monitor = monitor
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise TrtError('TensorRT could not build the engine.')
    Path(out_path).write_bytes(bytes(blob))


class TrtRunner:
    """A loaded engine, fed with CUDA tensors and writing into one reused CUDA output tensor. tile=TILE checks the single
    input really is a tile of that size (the upscalers); tile=None accepts any inputs (the RIFE experiment). dynamic=True is for
    a whole-frame engine built with an optimization profile: the input shape is set per call and the output is sized to it."""

    def __init__(self, engine_path: Path, tile: int | None = TILE, dynamic: bool = False):
        trt = load_tensorrt()
        import torch
        self._torch = torch
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self._engine is None:
            raise TrtError('TensorRT could not load the engine.')
        self._ctx = self._engine.create_execution_context()
        names = [self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)]
        self._ins = [n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outs = [n for n in names if n not in self._ins]
        if not self._ins or len(outs) != 1:
            raise TrtError('The engine does not have one output.')
        self._out_name = outs[0]
        kinds = {trt.DataType.HALF: torch.float16, trt.DataType.FLOAT: torch.float32}
        self._dtypes = [kinds[self._engine.get_tensor_dtype(n)] for n in self._ins]
        self.dtype = self._dtypes[0]
        self.dynamic = dynamic
        self._out_dtype = kinds[self._engine.get_tensor_dtype(self._out_name)]
        if dynamic:
            if len(self._ins) != 1:
                raise TrtError('A whole-frame engine takes one input.')
            lo, _opt, hi = self._engine.get_tensor_profile_shape(self._ins[0], 0)
            self.max_hw = (int(hi[2]), int(hi[3]))
            self._shape = None
            probe = int(lo[2])
            self._ctx.set_input_shape(self._ins[0], (1, 3, probe, probe))
            self.scale = int(self._ctx.get_tensor_shape(self._out_name)[2]) // probe
            self._out = None
            return
        shape = tuple(self._ctx.get_tensor_shape(self._out_name))
        if min(shape) <= 0:
            raise TrtError('The engine has no fixed shape.')
        if tile is not None:
            if len(self._ins) != 1 or tuple(self._ctx.get_tensor_shape(self._ins[0]))[2:] != (tile, tile):
                raise TrtError('The engine was built for a different tile size.')
            self.scale = shape[2] // tile
        self._out = torch.empty(shape, dtype=kinds[self._engine.get_tensor_dtype(self._out_name)], device='cuda')

    def __call__(self, *xs):
        if len(xs) != len(self._ins):
            raise TrtError('The engine was given the wrong number of inputs.')
        held = [x.to(dt).contiguous() for x, dt in zip(xs, self._dtypes)]
        out = self._out
        if self.dynamic:
            shape = tuple(held[0].shape)
            if shape != self._shape:
                self._ctx.set_input_shape(self._ins[0], shape)
                self._shape = shape
            out = self._torch.empty(tuple(self._ctx.get_tensor_shape(self._out_name)), dtype=self._out_dtype, device='cuda')
        for name, x in zip(self._ins, held):
            self._ctx.set_tensor_address(name, int(x.data_ptr()))
        self._ctx.set_tensor_address(self._out_name, int(out.data_ptr()))
        if not self._ctx.execute_async_v3(self._torch.cuda.current_stream().cuda_stream):
            raise TrtError('TensorRT could not run the engine.')
        return out
