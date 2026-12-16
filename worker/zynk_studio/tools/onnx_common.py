"""Shared helpers for the decrypted Topaz ONNX models (download pin, ONNX Runtime, tiling, blending)."""
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..jobs import JobError

SITE_DIST = 'https://zynk4k.vercel.app/worker/dist'
ORT_DIST = SITE_DIST + '/ort'
# Pinned ONNX Runtime GPU wheel per (CUDA major, CPython tag): the Colab 2026.10 image is Python 3.13 + CUDA 13,
# the 2026.07 image is Python 3.12 + CUDA 12. The cu13 cp313 wheel is mirrored on our CDN as <100 MB parts.
ORT_BUILDS = {
    (13, 'cp313'): {
        'version': '1.32.0', 'file': 'onnxruntime_gpu-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl',
        'bytes': 251389345, 'sha256': 'd3cec70e7a7dcfb085e0e6458210211541a33ffbf89c6a6e4e3d6adf7262cd6d',
        'url': 'https://files.pythonhosted.org/packages/a9/b6/759cc7838e5640d30e365e3b8466987172526faabf1779f0bf776f566b1e/' + 'onnxruntime_gpu-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl',
        'parts': [f'onnxruntime_gpu-1.32.0-cp313.whl.part{i}' for i in range(1, 7)],
    },
    (13, 'cp312'): {
        'version': '1.32.0', 'file': 'onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl',
        'bytes': 251396935, 'sha256': '09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36',
        'url': 'https://files.pythonhosted.org/packages/ce/8b/c48e90baf9b9389c4c709dae202938e03a01c7ffc792888bafcf60e9a6b6/' + 'onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl',
        'parts': None,
    },
    (12, 'cp313'): {
        'version': '1.24.4', 'file': 'onnxruntime_gpu-1.24.4-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bytes': 252763446, 'sha256': 'bbdaa73f9055fb2a177425edbed651a1843a6239f9d5430e284f4e5f65440a33',
        'url': 'https://files.pythonhosted.org/packages/be/4e/56d11203d7a35e7d6a5ea735f5fecb8673537038c07323e8d3090a896547/' + 'onnxruntime_gpu-1.24.4-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'parts': None,
    },
    (12, 'cp312'): {
        'version': '1.24.4', 'file': 'onnxruntime_gpu-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bytes': 252765531, 'sha256': 'eb0e38f0c1ef3b76ae0081c8e51eed20dd8925aa916f0fc6f9b8b17d05610e99',
        'url': 'https://files.pythonhosted.org/packages/d0/2c/5b3fd4748cf7ed291eae541a37e426efc20ea04cb6e6a05768304ab0aa41/' + 'onnxruntime_gpu-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'parts': None,
    },
    (12, 'cp311'): {
        'version': '1.24.4', 'file': 'onnxruntime_gpu-1.24.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bytes': 252761835, 'sha256': 'c2a698659271c28220b3f56fe9b63f70eae3b3c36afa544201bf750b929a36dc',
        'url': 'https://files.pythonhosted.org/packages/9f/13/e080d758f2b60f71abe518c707135fb121d6a3019e0761ead89b5283ac3d/' + 'onnxruntime_gpu-1.24.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'parts': None,
    },
    (12, 'cp314'): {
        'version': '1.24.4', 'file': 'onnxruntime_gpu-1.24.4-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bytes': 252765395, 'sha256': 'af9dd7ef92d94c75e5523cf070e180f3d8cdbb2fc007dcea97ba71b03e3b96d6',
        'url': 'https://files.pythonhosted.org/packages/3e/5b/82b27f766b64f97c9a98b772dc07b608e900bd2faafdfa176b86d20be7f8/' + 'onnxruntime_gpu-1.24.4-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'parts': None,
    },
}

# Every decrypted model ZYNK ships. Big files are split into <100 MB parts on the site; the worker joins them.
MODELS = {
    'proteus': {
        'title': 'Proteus 4',
        'parts': ['prob-v4-fgnet-fp16-256x352-2x.onnx'],
        'bytes': 36522329,
        'sha256': '7ca10208cc7d1bafe0de3d0a68e22341f6bbd35343cd75fa04065eed02ee2e47',
    },
    'iris': {
        'title': 'Iris 3',
        'parts': ['iris-v3-fgnet-fp16-256x352-2x.onnx'],
        'bytes': 63891359,
        'sha256': 'a0dcc2d201100c409902614cd59d4a08d9cb45df878dd263462947185c80c6dc',
    },
    'chronos': {
        'title': 'Chronos 2',
        'parts': ['chr-v2-fp16-256x352.onnx.part1', 'chr-v2-fp16-256x352.onnx.part2'],
        'bytes': 177948961,
        'sha256': '20a9c66356cb1d5c2283302e652af5bb2f580031d4c551dc4c0bfe1de099eff2',
    },
    'apollo': {
        'title': 'Apollo 8',
        'parts': ['apo-v8-fp16-384x480.onnx.part1', 'apo-v8-fp16-384x480.onnx.part2', 'apo-v8-fp16-384x480.onnx.part3'],
        'bytes': 270244238,
        'sha256': '8be8b101f1681cdf46201d7a1ae5d988f974daaff433c7e50edab97ecde85f23',
    },
}

_LOCK = threading.Lock()
_ORT = None
_SESSIONS: dict = {}  # model id -> list of InferenceSessions (tiles run concurrently on separate sessions)
_RUNTIME: dict = {}
# Several small ONNX sessions on the same GPU overlap kernel launches and H2D copies: a 256x352 tile underuses a T4.
_POOL = max(1, min(6, int(os.environ.get('ZYNK_ONNX_WORKERS', '4') or 4)))


def _cache_file(cache: Path, key: str) -> Path:
    return Path(cache) / (hashlib.sha256(('zynk-component-v1:topaz-onnx:' + key).encode()).hexdigest()[:24] + '.onnx')


def ensure_model(cache: Path, key: str, progress=None) -> Path:
    """Downloads (parts joined) + SHA-256 verified once into the hidden cache."""
    spec = MODELS[key]
    dest = _cache_file(cache, key)
    if dest.is_file() and dest.stat().st_size == spec['bytes']:
        return dest
    Path(cache).mkdir(parents=True, exist_ok=True)
    part_file = dest.with_name(dest.name + '.part')
    h = hashlib.sha256()
    total = spec['bytes']
    done = 0
    last = 0.0
    title = spec['title']
    try:
        with part_file.open('wb') as out:
            for name in spec['parts']:
                req = urllib.request.Request(f'{SITE_DIST}/{name}', headers={'User-Agent': 'zynk-studio-colab'})
                with urllib.request.urlopen(req, timeout=180) as r:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
                        done += len(chunk)
                        now = time.time()
                        if progress is not None and now - last > 0.4:
                            last = now
                            progress.busy(f'Downloading the {title} model ({min(100, int(100 * done / total))}%)')
    except Exception:
        part_file.unlink(missing_ok=True)
        raise JobError(f'Could not download the {title} model. Check the connection and try again.') from None
    if done != total or h.hexdigest() != spec['sha256']:
        part_file.unlink(missing_ok=True)
        raise JobError('Download was damaged, try again.')
    part_file.replace(dest)
    return dest


def _gpu_present() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return shutil.which('nvidia-smi') is not None


def _busy(progress, message: str) -> None:
    if progress is not None:
        try:
            progress.busy(message)
        except Exception:
            pass


def _py_tag() -> str:
    return f'cp{sys.version_info.major}{sys.version_info.minor}'


def _cuda_major() -> int:
    try:
        import torch
        m = re.match(r'(\d+)', str(getattr(torch.version, 'cuda', '') or ''))
        if m:
            return int(m.group(1))
    except Exception:
        pass
    try:
        out = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r'CUDA Version:\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 12


def _stream_to(url: str, out_path: Path, on_chunk, timeout: int = 180) -> None:
    req = urllib.request.Request(url, headers={'User-Agent': 'zynk-studio-colab'})
    with urllib.request.urlopen(req, timeout=timeout) as r, out_path.open('wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            on_chunk(len(chunk))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _download_ort_wheel(cache: Path, spec: dict, progress=None) -> Path:
    dest_dir = Path(cache) / 'wheels'
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec['file']
    total = int(spec['bytes'])
    if dest.is_file() and dest.stat().st_size == total and _sha256_file(dest) == spec['sha256']:
        _busy(progress, 'Installing the ONNX GPU runtime…')
        return dest
    temp = dest.with_name(dest.name + '.part')
    temp.unlink(missing_ok=True)
    done = [0]
    lock = threading.Lock()

    def add(n: int) -> None:
        with lock:
            done[0] += n

    parts = spec.get('parts')
    ok = False
    if parts:
        part_dir = dest_dir / 'parts'
        part_dir.mkdir(parents=True, exist_ok=True)
        part_files = [part_dir / name for name in parts]

        def fetch_part(idx: int) -> None:
            tmp = part_files[idx].with_name(part_files[idx].name + '.tmp')
            tmp.unlink(missing_ok=True)
            _stream_to(f'{ORT_DIST}/{parts[idx]}', tmp, add)
            tmp.replace(part_files[idx])

        try:
            with ThreadPoolExecutor(max_workers=min(6, len(parts))) as pool:
                futures = [pool.submit(fetch_part, i) for i in range(len(parts))]
                last = -1
                while not all(f.done() for f in futures):
                    pct = min(100, int(100 * done[0] / total))
                    if pct != last:
                        last = pct
                        _busy(progress, f'Downloading the ONNX GPU runtime ({pct}%)')
                    time.sleep(0.25)
                for f in futures:
                    f.result()
            h = hashlib.sha256()
            with temp.open('wb') as out:
                for p in part_files:
                    with p.open('rb') as f:
                        for block in iter(lambda: f.read(1 << 20), b''):
                            out.write(block)
                            h.update(block)
            if temp.stat().st_size == total and h.hexdigest() == spec['sha256']:
                ok = True
            else:
                temp.unlink(missing_ok=True)
        except Exception:
            temp.unlink(missing_ok=True)
        finally:
            for p in part_files:
                p.unlink(missing_ok=True)
            try:
                part_dir.rmdir()
            except OSError:
                pass
    if not ok:
        with lock:
            done[0] = 0
        temp.unlink(missing_ok=True)
        last_t = [0.0]
        last_pct = [-1]

        def on_direct(n: int) -> None:
            add(n)
            now = time.time()
            pct = min(100, int(100 * done[0] / total))
            if pct != last_pct[0] and (now - last_t[0] > 0.35 or pct == 100):
                last_t[0], last_pct[0] = now, pct
                _busy(progress, f'Downloading the ONNX GPU runtime ({pct}%)')

        _stream_to(spec['url'], temp, on_direct)
        if temp.stat().st_size != total or _sha256_file(temp) != spec['sha256']:
            temp.unlink(missing_ok=True)
            raise ValueError('ONNX runtime download was damaged')
    temp.replace(dest)
    return dest


def _install_gpu_runtime(cache: Path, progress=None) -> bool:
    spec = ORT_BUILDS.get((_cuda_major(), _py_tag()))
    ok = False
    if spec is not None:
        try:
            wheel = _download_ort_wheel(cache, spec, progress)
            _busy(progress, 'Installing the ONNX GPU runtime…')
            r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--no-index', str(wheel)],
                               capture_output=True, timeout=300)
            ok = r.returncode == 0
        except Exception:
            ok = False
        if not ok:
            try:
                _busy(progress, 'Installing the ONNX GPU runtime…')
                r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps',
                                    f"onnxruntime-gpu=={spec['version']}"], capture_output=True, timeout=900)
                ok = r.returncode == 0
            except Exception:
                ok = False
    else:
        try:
            _busy(progress, 'Installing the ONNX GPU runtime…')
            r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'onnxruntime-gpu'],
                               capture_output=True, timeout=900)
            ok = r.returncode == 0
        except Exception:
            ok = False
    return ok


def _preload_ort(ort) -> None:
    """Loads CUDA/cuDNN libraries shipped by the Colab PyTorch wheels so the CUDA provider finds them."""
    try:
        fn = getattr(ort, 'preload_dlls', None)
        if callable(fn):
            fn()
    except Exception:
        pass


def ort_module(progress=None, cache=None):
    global _ORT
    if _ORT is not None:
        return _ORT
    if _gpu_present():
        have = False
        try:
            from importlib.metadata import version
            version('onnxruntime-gpu')
            have = True
        except Exception:
            pass
        if not have:
            _install_gpu_runtime(Path(cache) if cache is not None else Path('/tmp/.zynk-cache'), progress)
            for name in list(sys.modules):
                if name == 'onnxruntime' or name.startswith('onnxruntime.'):
                    del sys.modules[name]
        try:
            import onnxruntime as ort
            _preload_ort(ort)
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                _ORT = ort
                return ort
        except Exception:
            pass
        # A GPU session must really run on CUDA: a silent CPU fallback turns a 2-minute clip into a 20-minute job.
        raise JobError('The ONNX GPU runtime is not active in this Colab session. Close the notebook tab, choose a T4 '
                       'GPU (Runtime → Change runtime type), press play on the cell again and reconnect.')
    if importlib.util.find_spec('onnxruntime') is None:
        if progress is not None:
            progress.busy('Installing the ONNX runtime (first use)…')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime'], capture_output=True, timeout=900)
        for name in list(sys.modules):
            if name == 'onnxruntime' or name.startswith('onnxruntime.'):
                del sys.modules[name]
    import onnxruntime as ort
    _preload_ort(ort)
    _ORT = ort
    return ort


def sessions(cache: Path, key: str, progress=None) -> list:
    """Cached InferenceSessions for one model (weights downloaded once). Tiles run on different sessions in parallel."""
    with _LOCK:
        if key in _SESSIONS:
            return _SESSIONS[key]
        path = ensure_model(cache, key, progress)
        ort = ort_module(progress, cache)
        _preload_ort(ort)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        avail = ort.get_available_providers()
        providers = [p for p in ('CUDAExecutionProvider', 'DmlExecutionProvider') if p in avail] + ['CPUExecutionProvider']
        gpu = _gpu_present()
        made: list = []
        try:
            for i in range(_POOL):
                sess = ort.InferenceSession(str(path), so, providers=providers)
                if gpu and 'CUDAExecutionProvider' not in sess.get_providers():
                    raise JobError('The ONNX runtime fell back to the CPU on this GPU session. Close the notebook tab, '
                                   'choose a T4 GPU, press play on the cell again and reconnect.')
                made.append(sess)
        except Exception:
            for sess in made:
                try:
                    del sess
                except Exception:
                    pass
            raise
        if not made:
            raise JobError('The ONNX model could not be loaded. Run the notebook cell again.')
        _SESSIONS[key] = made
        _RUNTIME.update({'ort': getattr(ort, '__version__', '?'), 'providers': list(made[0].get_providers()),
                         'sessions': len(made)})
        return made


def session(cache: Path, key: str, progress=None):
    """Backward-compatible single session."""
    return sessions(cache, key, progress)[0]


def runtime_info() -> dict:
    """Shown by /api/status so a CPU fallback is visible instead of hiding behind a slow job."""
    return {'ort': str(_RUNTIME.get('ort') or ''), 'providers': list(_RUNTIME.get('providers') or []),
            'sessions': int(_RUNTIME.get('sessions') or 0), 'pool': _POOL}


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def blend_window(th: int, tw: int, scale: int = 1) -> np.ndarray:
    """Separable triangle window, expanded scale x for the output tile; shape (th*scale, tw*scale, 1)."""
    wy = np.minimum(np.arange(th, dtype=np.float32) + 1, th + 1 - (np.arange(th, dtype=np.float32) + 1))
    wx = np.minimum(np.arange(tw, dtype=np.float32) + 1, tw + 1 - (np.arange(tw, dtype=np.float32) + 1))
    w = wy[:, None] * wx[None, :]
    if scale > 1:
        w = np.repeat(np.repeat(w, scale, axis=0), scale, axis=1)
    return w.astype(np.float32)[..., None]


def pad_to_tile(frame: np.ndarray, th: int, tw: int) -> tuple[np.ndarray, int, int]:
    """Edge-pads a float frame to at least one tile; returns (padded, h, w)."""
    h, w = frame.shape[:2]
    hp, wp = max(h, th), max(w, tw)
    if hp != h or wp != w:
        frame = np.pad(frame, ((0, hp - h), (0, wp - w), (0, 0)), mode='edge')
    return frame, h, w
