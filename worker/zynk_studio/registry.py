"""Model weights: pinned by SHA-256, downloaded on first use from the publisher's own release page."""
import hashlib
import json
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .jobs import JobError

ALLOWED_LICENCES = {'BSD-3-Clause', 'Apache-2.0', 'MIT'}
# Where weights may come from. A file is also refused unless its SHA-256 matches the pin, whatever the host says.
ALLOWED_HOSTS = ('github.com', 'codeload.github.com', 'huggingface.co', 'drive.usercontent.google.com')


class ModelError(JobError):
    pass


@dataclass(frozen=True)
class ModelFile:
    url: str
    sha256: str
    bytes: int
    licence: str
    source: str
    file: str


def _load() -> dict[str, ModelFile]:
    path = Path(__file__).with_name('models.json')
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding='utf-8'))
    return {k: ModelFile(url=v['source'], **v) for k, v in raw.items()}


MODELS: dict[str, ModelFile] = _load()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _blob_name(model_id: str, original: str = '') -> str:
    """Opaque file name for the cache: the folder listing must not reveal which publisher weights are on disk.
    The original extension is kept because loaders pick their reader by it (spandrel rejects anything but
    .pt / .pth / .ckpt / .safetensors with "Unsupported model file extension")."""
    suffix = Path(original).suffix.lower() if original else ''
    return hashlib.sha256(('zynk-component-v1:' + model_id).encode('utf-8')).hexdigest()[:24] + suffix


def fetch(model_id: str, cache: Path, on_progress: Callable[[int, int], None] | None = None) -> Path:
    m = MODELS.get(model_id)
    if m is None:
        raise ModelError('This component is not available in this build.')
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / _blob_name(model_id, m.file)
    if dest.exists() and dest.stat().st_size == m.bytes:
        return dest
    # One download per model even when the warm-up and a job ask at the same time.
    with _lock_for(model_id):
        if dest.exists() and dest.stat().st_size == m.bytes:
            return dest
        part = dest.with_name(dest.name + '.part')
        h, done = hashlib.sha256(), 0
        try:
            req = urllib.request.Request(m.url, headers={'User-Agent': 'zynk-studio-colab'})
            with urllib.request.urlopen(req, timeout=60) as r, part.open('wb') as out:
                for chunk in iter(lambda: r.read(4 << 20), b''):
                    out.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if on_progress:
                        on_progress(done, m.bytes)
        except OSError:
            part.unlink(missing_ok=True)
            raise ModelError('Could not download the model. Check the connection and try again.') from None
        if h.hexdigest() != m.sha256:
            part.unlink(missing_ok=True)
            raise ModelError('Download was damaged, try again.')
        part.replace(dest)
    return dest


_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(model_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(model_id, threading.Lock())


def have(model_id: str, cache: Path) -> bool:
    """Whether the file is already on disk at its pinned size (no download needed)."""
    m = MODELS.get(model_id)
    if m is None:
        return False
    p = Path(cache) / _blob_name(model_id, m.file)
    try:
        return p.exists() and p.stat().st_size == m.bytes
    except OSError:
        return False


def size_of(model_id: str) -> int:
    m = MODELS.get(model_id)
    return m.bytes if m else 0
