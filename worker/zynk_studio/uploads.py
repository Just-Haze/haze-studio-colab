"""Chunked, resumable uploads. The page cuts a file into CHUNK_SIZE pieces (a quick tunnel refuses bodies over 100 MB),
puts each one, then asks us to put them together. Nothing here holds a whole file in memory.

THE CONTRACT (all routes need the bearer token)
  POST   /api/uploads {name,size}            -> 200 {id, chunkSize}   | 413 too_large | 415 unsupported_type | 429 busy | 507 no_space
  PUT    /api/uploads/<id>/<i>   (raw body)  -> 200 {received}        (a retry of the same piece replaces it)
  POST   /api/uploads/<id>/finish            -> 200 {state:'ready', fileId, name, kind, width, height, fps, durationS}  when done at once
                                             -> 202 {state:'assembling', id}  when it is put together in the background
                                                (one piece, or a file up to SYNC_LIMIT, is done at once; a bigger one is not, because a quick
                                                tunnel cuts a request off after about 100 s). Calling finish again while assembling
                                                returns the same 202, and after it is ready the same 200: it is safe to retry.
  GET    /api/uploads/<id>                   -> 200 {state:'open', received, count} | {state:'assembling'} | {state:'ready', ...file}
                                                | {state:'failed', error, message} ; 404 when unknown. Poll about every 2 s after a 202
                                                until 'ready' or 'failed'. 'failed' with error 'incomplete' keeps the pieces: put the
                                                missing ones and call finish again. Any other failure is final: start a new upload.
  DELETE /api/uploads/<id>                   -> 204 (also while assembling: the work is dropped)
Every error is {error: code, message: plain words}.
"""
import math
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .formats import IMAGE_EXTS, VIDEO_EXTS, safe_base
from .jobs import JobError
from .media import probe as real_probe

CHUNK_SIZE = 32 * 1024 * 1024
MAX_BODY = 64 * 1024 * 1024
MAX_FILE = 20 * 1024 ** 3
MAX_OPEN = 50
ID_RE = re.compile(r'^[0-9a-f]{32}$')
COPY_BLOCK = 4 * 1024 * 1024
SYNC_LIMIT = 256 * 1024 ** 2  # up to this size finish puts the pieces together inside the request
MIN_FREE = 1024 ** 3          # always keep this much of the disk free
AUDIO_EXTS = {'.mp3', '.wav', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.wma', '.aiff'}
IDLE_S = 3600  # an open upload nobody has touched for this long is deleted


class UploadError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class StoredFile:
    id: str
    name: str
    path: Path
    kind: str
    width: int
    height: int
    fps: float
    duration: float

    def to_dict(self) -> dict:
        return {'fileId': self.id, 'name': self.name, 'kind': self.kind, 'width': self.width, 'height': self.height,
                'fps': self.fps, 'durationS': self.duration}


@dataclass
class _Open:
    id: str
    name: str
    size: int
    count: int
    folder: Path
    result: StoredFile | None = None
    touched: float = 0.0
    state: str = 'open'      # open | assembling | ready | failed
    error: 'UploadError | None' = None
    aborted: bool = False


class UploadStore:
    def __init__(self, root: Path, chunk_size: int = CHUNK_SIZE, max_body: int = MAX_BODY, max_file: int = MAX_FILE,
                 max_open: int = MAX_OPEN, probe: Callable = real_probe, clock: Callable[[], float] = time.monotonic,
                 free_space: Callable[[], int] | None = None, sync_limit: int = SYNC_LIMIT):
        self.clock = clock
        self.sync_limit = sync_limit
        self.root = Path(root)
        self.chunk_size, self.max_body, self.max_file, self.max_open, self.probe = chunk_size, max_body, max_file, max_open, probe
        self._open: dict[str, _Open] = {}
        self._files: dict[str, StoredFile] = {}
        self._lock = threading.Lock()
        self._free = free_space or (lambda: shutil.disk_usage(self.root).free)
        (self.root / 'uploads').mkdir(parents=True, exist_ok=True)
        (self.root / 'files').mkdir(parents=True, exist_ok=True)

    def _need_space(self, nbytes: int) -> None:
        try:
            free = self._free()
        except OSError:
            return
        if free < nbytes + MIN_FREE:
            raise UploadError(507, 'no_space', 'This GPU session is out of disk space. Remove finished files or restart the session.')

    # --- start ---------------------------------------------------------------------------------------------------
    def create(self, name, size) -> str:
        if not isinstance(name, str) or not name.strip() or isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise UploadError(400, 'bad_request', 'Tell us the file name and its size.')
        ext = _extension(name)
        if ext in AUDIO_EXTS:
            raise UploadError(415, 'unsupported_type', 'That is an audio file. ZYNK Studio works on videos and photos: choose an MP4, MOV, WebM, MKV, PNG, JPG or WebP file.')
        if ext not in VIDEO_EXTS | IMAGE_EXTS:
            raise UploadError(415, 'unsupported_type', 'ZYNK Studio works on videos and photos: choose an MP4, MOV, WebM, MKV, PNG, JPG or WebP file.')
        if size > self.max_file:
            raise UploadError(413, 'too_large', f'That file is over {self.max_file // 1024 ** 3} GB.')
        self._need_space(size * 2)  # the pieces, then the whole file
        with self._lock:
            self._reap()
            if sum(1 for u in self._open.values() if u.result is None) >= self.max_open:
                raise UploadError(429, 'busy', 'Too many uploads are open. Finish or wait for the others first.')
            uid = uuid.uuid4().hex
            folder = self.root / 'uploads' / uid
            folder.mkdir()
            self._open[uid] = _Open(uid, safe_base(name) + ext, size, math.ceil(size / self.chunk_size), folder, touched=self.clock())
        return uid

    def _reap(self) -> None:
        """Deletes uploads idle for over an hour (folder included). Call with the lock held."""
        now = self.clock()
        for uid in [u for u, up in self._open.items() if now - up.touched > IDLE_S and up.state != 'assembling']:
            shutil.rmtree(self._open[uid].folder, ignore_errors=True)
            del self._open[uid]

    def abort(self, uid: str) -> None:
        """Drops an open upload and its pieces (a finished upload's file is not touched: see delete_file)."""
        with self._lock:
            up = self._get(uid)
            up.aborted = True  # an assembling thread sees this and cleans up after itself
            if up.state != 'assembling':
                shutil.rmtree(up.folder, ignore_errors=True)
            del self._open[uid]

    def delete_file(self, fid, in_use: Callable[[str], bool]) -> None:
        with self._lock:
            stored = self._files.get(fid) if isinstance(fid, str) else None
            if stored is None:
                raise UploadError(404, 'not_found', 'That file is not on this GPU.')
            if in_use(fid):
                raise UploadError(409, 'in_use', 'A job is still using this file. Cancel it first.')
            del self._files[fid]
            shutil.rmtree(stored.path.parent, ignore_errors=True)

    # --- chunks --------------------------------------------------------------------------------------------------
    def _get(self, uid: str) -> _Open:
        up = self._open.get(uid) if isinstance(uid, str) and ID_RE.fullmatch(uid) else None
        if up is None:
            raise UploadError(404, 'not_found', 'That upload is not open any more. Start it again.')
        return up

    def expected_length(self, uid: str, index) -> int:
        up = self._get(uid)
        up.touched = self.clock()
        if up.result is not None or up.state == 'assembling':
            raise UploadError(409, 'finished', 'This upload is already finished.')
        if up.state == 'failed' and up.error is not None and up.error.code != 'incomplete':
            raise UploadError(409, 'failed', 'This upload failed. Start it again.')
        if not isinstance(index, int) or not 0 <= index < up.count:
            raise UploadError(400, 'bad_chunk', 'That piece does not belong to this file.')
        return up.size - index * self.chunk_size if index == up.count - 1 else self.chunk_size

    def part_path(self, uid: str, index: int) -> Path:
        return self._get(uid).folder / f'{index}.part'

    def temp_path(self, uid: str, index: int) -> Path:
        return self._get(uid).folder / f'{index}.{uuid.uuid4().hex}.tmp'

    def commit(self, uid: str, index: int, tmp: Path, received: int) -> int:
        """Moves a fully received piece into place. A retry of the same index replaces the old one."""
        if received != self.expected_length(uid, index):
            tmp.unlink(missing_ok=True)
            raise UploadError(400, 'bad_chunk', 'That piece is the wrong size. Send it again.')
        os.replace(tmp, self.part_path(uid, index))
        return received

    # --- finish --------------------------------------------------------------------------------------------------
    def status(self, uid: str) -> dict:
        """What the page polls: state open | assembling | ready | failed (see the contract at the top)."""
        up = self._get(uid)
        up.touched = self.clock()
        if up.state == 'ready' and up.result is not None:
            return {'state': 'ready', **up.result.to_dict()}
        if up.state == 'failed' and up.error is not None:
            return {'state': 'failed', 'error': up.error.code, 'message': up.error.message}
        if up.state == 'assembling':
            return {'state': 'assembling', 'id': uid}
        received = sum(1 for i in range(up.count) if (up.folder / f'{i}.part').exists())
        return {'state': 'open', 'received': received, 'count': up.count}

    def finish(self, uid: str, wait: bool = False) -> dict:
        """Starts (or repeats) putting the pieces together. Returns the status; the file when it was done at once.
        wait=True always finishes it inside the call (tests, small files)."""
        with self._lock:
            up = self._get(uid)
            up.touched = self.clock()
            if up.state in ('ready', 'assembling'):
                return self.status(uid)
            if up.state == 'failed' and up.error is not None and up.error.code != 'incomplete':
                raise up.error  # unreadable and the like: the same answer again, the pieces are gone
            parts = [up.folder / f'{i}.part' for i in range(up.count)]
            if not all(p.exists() for p in parts):
                raise UploadError(409, 'incomplete', 'Some pieces are missing. Send them again.')
            if up.count > 1:
                self._need_space(up.size)
            up.state, up.error = 'assembling', None
        if wait or up.count == 1 or up.size <= self.sync_limit:
            self._assemble(up)
            if up.state == 'failed' and up.error is not None:
                raise up.error
            return self.status(uid) if not up.aborted else {'state': 'failed', 'error': 'not_found', 'message': 'That upload was cancelled.'}
        threading.Thread(target=self._assemble, args=(up,), daemon=True, name=f'zynk-assemble-{up.id[:8]}').start()
        return {'state': 'assembling', 'id': uid}

    def _assemble(self, up: _Open) -> None:
        folder = self.root / 'files' / uuid.uuid4().hex
        fid = folder.name
        try:
            folder.mkdir()
            dest = folder / f'in{Path(up.name).suffix}'
            parts = [up.folder / f'{i}.part' for i in range(up.count)]
            if len(parts) == 1:
                if parts[0].stat().st_size != up.size:
                    raise UploadError(409, 'incomplete', 'The pieces do not add up to the file. Send it again.')
                os.replace(parts[0], dest)  # one piece: the file is the piece, nothing is copied
            else:
                with dest.open('wb') as out:
                    for p in parts:
                        with p.open('rb') as src:
                            shutil.copyfileobj(src, out, COPY_BLOCK)
                if dest.stat().st_size != up.size:
                    raise UploadError(409, 'incomplete', 'The pieces do not add up to the file. Send it again.')
            try:
                info = self.probe(dest)
            except JobError as e:
                raise UploadError(422, 'unreadable', str(e)) from None
            except Exception:
                raise UploadError(422, 'unreadable', 'This file could not be read.') from None
            if up.aborted:
                raise UploadError(409, 'cancelled', 'That upload was cancelled.')
            stored = StoredFile(fid, up.name, dest, 'image' if info.image else 'video', info.w, info.h,
                                0 if info.image else info.fps, 0 if info.image else round(info.duration, 3))
            with self._lock:
                up.result, up.state = stored, 'ready'
                self._files[fid] = stored
            shutil.rmtree(up.folder, ignore_errors=True)
        except UploadError as e:
            shutil.rmtree(folder, ignore_errors=True)
            self._fail(up, e)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            self._fail(up, UploadError(500, 'assemble_failed', 'Putting the file together failed. Try the upload again.'))

    def _fail(self, up: _Open, err: UploadError) -> None:
        up.error, up.state = err, 'failed'
        if err.code != 'incomplete' or up.aborted:  # an incomplete one keeps its pieces so the page can add the missing ones
            shutil.rmtree(up.folder, ignore_errors=True)

    def file(self, fid) -> StoredFile | None:
        return self._files.get(fid) if isinstance(fid, str) else None


def _extension(name: str) -> str:
    base = name.replace(chr(92), '/').rsplit('/', 1)[-1]
    return '.' + base.rsplit('.', 1)[1].lower() if '.' in base else ''
