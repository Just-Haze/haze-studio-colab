"""Shared passes: each reads a video, changes every frame, writes the next file."""
import dataclasses
import math
import os
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from ..formats import safe_base
from ..gpu import DowngradeNeeded, GpuOutOfMemory, TileState
from ..jobs import JobError
from ..encode import asks_for_encode, container_ext, final_encoder
from ..media import FrameWriter, MediaInfo, mux, probe, read_frames
from ..settings import MAX_FPS, MODEL_SCALE, out_frame_count, output_size, resolve_fps

SIZES_DOWN = {'8K': '6K', '6K': '4K', '4K': '1440p', '1440p': '1080p'}
OOM_MESSAGES = {
    'Fixing faces': 'Not enough GPU memory to fix faces at this size. Turn off Fix faces or pick a smaller size.',
    'Cutting out': 'Not enough GPU memory to cut out this video. Try a shorter or smaller clip.',
}
SMOOTH_OOM = 'Not enough GPU memory to smooth this video at this size. Pick a smaller size or keep the frame rate.'
# MAX_FPS (480) is the frame-generation ceiling and lives in settings.py next to the fps choices.


class Cancelled(Exception):
    pass


class Prefetch:
    """Reads frames a few ahead on a second thread, so the GPU is never waiting for ffmpeg's pipe. Errors from the reader come
    out of next() in order; close() stops the reader and closes the source."""
    _END = object()

    def __init__(self, source, depth: int = 3):
        self._source = source
        self._q: queue.Queue = queue.Queue(depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._pump, name='frame-prefetch', daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.05)
                return True
            except queue.Full:
                pass
        return False

    def _pump(self) -> None:
        try:
            for frame in self._source:
                if not self._put(frame):
                    break
            else:
                self._put(self._END)
        except BaseException as e:  # handed to the consumer, who raises it where the frame would have been
            self._put(e)
        finally:
            if self._stop.is_set():
                close = getattr(self._source, 'close', None)
                if close:
                    try:
                        close()
                    except Exception:
                        pass

    def __iter__(self):
        return self

    def __next__(self):
        item = self._q.get()
        if item is self._END:
            raise StopIteration
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=5)


class Workspace:
    """Temporary pass files beside the job's input; removed when the tool finishes."""

    def __init__(self, job):
        self.dir = Path(job.input).parent
        self.final = self.dir / 'out.mp4'
        self._n = 0
        self._tmp: list[Path] = []

    def tmp(self) -> Path:
        self._n += 1
        p = self.dir / f'pass{self._n}.tmp.mp4'
        self._tmp.append(p)
        return p

    def cleanup(self, keep_final: bool) -> None:
        for p in self._tmp:
            p.unlink(missing_ok=True)
        if not keep_final:
            self.final.unlink(missing_ok=True)


def run_tool(job, progress, body: Callable[[Workspace], Path]) -> Path | None:
    ws = Workspace(job)
    try:
        out = body(ws)
    except Cancelled:
        ws.cleanup(keep_final=False)
        return None
    except BaseException:
        ws.cleanup(keep_final=False)
        raise
    ws.cleanup(keep_final=True)
    return out


def changes_made(info: MediaInfo) -> list[str]:
    """What reading the clip changes without being asked, in plain words: the page shows these on the job."""
    out = []
    if info.rotation % 360:
        out.append('This video was stored sideways, so it was turned upright.')
    if info.hdr:
        out.append('HDR colours were converted to standard colours.')
    if info.vfr:
        out.append(f'The frame rate was uneven, so it was made steady at {round(info.fps)}fps.')
    if info.w % 2 or info.h % 2:
        out.append('This video has an odd size, so it was trimmed by one pixel to fit the encoder.')
    return out


def read_step(job, progress) -> MediaInfo:
    from ..images import is_image
    progress.step('Reading image' if is_image(job.input) else 'Reading video', 1)
    info = probe(job.input)
    if info.frames <= 0:
        raise JobError('This video has no frames.')
    if not info.image:
        for n in changes_made(info):
            progress.note(n)
    if not info.image and info.fps > MAX_FPS + 0.5:
        # 480 fps is the ceiling we write; every pass reads the clip at this rate (ffmpeg's fps filter drops the rest).
        progress.note(f'Made {MAX_FPS}fps, the highest frame rate ZYNK writes')
        info = dataclasses.replace(info, fps=float(MAX_FPS), frames=max(1, math.floor(info.duration * MAX_FPS)))
    progress.tick()
    return info


def _writer(dst: Path, w: int, h: int, fps: float, progress, *, last: bool, export, out_size=None) -> FrameWriter:
    """The final pass writes with the Export choices; passes in between write near-lossless work files."""
    if not last:
        return FrameWriter(dst, w, h, fps, 'h264', quality='work', out_size=out_size)
    ow, oh = out_size or (w, h)
    enc = final_encoder(export, ow, oh)
    if enc.note:
        progress.note(enc.note)
    return FrameWriter(dst, w, h, fps, encoder=enc, out_size=out_size)


def frame_pass(src: Path, dst: Path, info: MediaInfo, progress, name: str, fn, *, read_size=None,
               out_size=None, last=False, export=None) -> Path:
    progress.step(name, info.frames)
    sample_w, sample_h = read_size or (info.w, info.h)
    writer = None
    frames = None
    try:
        frames = Prefetch(read_frames(src, info, size=read_size))
        for frame in frames:
            if progress.cancelled:
                raise Cancelled()
            try:
                result = fn(frame)
            except GpuOutOfMemory:
                raise JobError(OOM_MESSAGES.get(name, 'Not enough GPU memory for this video. Pick a smaller size.')) from None
            if writer is None:
                rh, rw = result.shape[:2]
                writer = _writer(dst, rw, rh, info.fps, progress, last=last, export=export, out_size=out_size)
            writer.write(result)
            progress.tick()
        if writer is None:
            raise JobError('This video has no frames.')
        writer.close()
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    finally:
        if frames is not None:
            frames.close()
    return dst


def _model_input(info: MediaInfo, final: tuple[int, int], model_scale: int) -> tuple[int, int] | None:
    """The model's output is kept to at most twice the final size: the clip is read smaller when it is bigger than that."""
    cap = 2 * min(final) // model_scale
    short = min(info.w, info.h)
    if short <= cap:
        return None
    f = cap / short
    return max(2, round(info.w * f) // 2 * 2), max(2, round(info.h * f) // 2 * 2)


def _sizes_below(size: str) -> list[str]:
    out = []
    while size in SIZES_DOWN:
        size = SIZES_DOWN[size]
        out.append(size)
    return out


def upscale_pass(ws: Workspace, src: Path, info: MediaInfo, size: str, scale: int, progress, nets, model: str, cleanup,
                 last: bool, export=None, noise: int = 0) -> tuple[Path, bool]:
    """Upscales (or resizes) to output_size(size, scale), with Sharpen and Dehalo in the same pass. When the GPU runs
    out of memory it drops to the next size that is really smaller. Returns (video, whether a pass ran)."""
    while True:
        tw, th = output_size(info.w, info.h, size, scale)
        if (tw, th) == (info.w, info.h):
            return src, False
        if min(tw, th) < min(info.w, info.h):
            fin = nets.finisher(cleanup.sharpen, cleanup.dehalo) if cleanup.finishing else (lambda f: f)
            try:
                return frame_pass(src, ws.tmp(), info, progress, 'Resizing', fin, read_size=(tw, th), last=last,
                                  export=export), True
            finally:
                nets.release()
        up = nets.upscaler(model, cleanup.detail, cleanup.sharpen, cleanup.dehalo, noise=noise)
        read_size = _model_input(info, (tw, th), getattr(up, 'scale', MODEL_SCALE.get(model, 4)))
        tiles = TileState()
        try:
            dst = frame_pass(src, ws.tmp(), info, progress, 'Upscaling', lambda f: tiles.run(lambda t: up(f, t)),
                             read_size=read_size, out_size=(tw, th), last=last, export=export)
            nets.release()
            return dst, True
        except DowngradeNeeded:
            nets.release()
            smaller = next((d for d in _sizes_below(size) if min(output_size(info.w, info.h, d, scale)) < min(tw, th)), None)
            if smaller is None:
                raise JobError('Not enough GPU memory for this video. Try a shorter clip.') from None
            progress.note(f'Not enough GPU memory for {size}, made {smaller} instead.')
            size = smaller


def smooth_pass(src: Path, dst: Path, info: MediaInfo, target_fps: float | None, progress, nets, model: str, last: bool,
                export=None, *, slowmo: int = 1, dedupe: bool = False, stats: dict | None = None) -> Path:
    """New frames between the clip's own. target_fps None keeps the clip's rate. Slow motion makes slowmo x the frames
    at the same rate (the clip gets slowmo x longer); dedupe first turns short runs of repeated frames into in-betweens."""
    try:
        return _smooth(src, dst, info, target_fps, progress, nets, model, last, export, slowmo, dedupe, stats)
    except GpuOutOfMemory:
        nets.release()
        if model in ('film', 'chronos'):
            progress.note('Not enough GPU memory for Big, fast moves at this size, so Everyday smoothing was used.')
            return smooth_pass(src, dst, info, target_fps, progress, nets, 'rife', last, export, slowmo=slowmo, dedupe=dedupe,
                               stats=stats)
        raise JobError(SMOOTH_OOM) from None


def _smooth(src: Path, dst: Path, info: MediaInfo, target_fps: float | None, progress, nets, model: str, last: bool,
            export=None, slowmo: int = 1, dedupe: bool = False, stats: dict | None = None) -> Path:
    from .motion import replace_duplicates
    out_fps = min(target_fps or info.fps, MAX_FPS)
    rate = out_fps * slowmo  # output frames per second of the source's time
    # Real interpolated frame count: N + (N-1)(k-1) — frames are added between existing ones, never after the last.
    n_out = out_frame_count(info.frames, info.fps, out_fps, slowmo)
    progress.step('Smoothing motion', n_out)
    interp = nets.interpolator(model)
    source = read_frames(src, info)
    frames = replace_duplicates(source, interp, stats if stats is not None else {}) if dedupe else source
    cur, nxt, idx = next(frames, None), next(frames, None), 0
    if cur is None:
        raise JobError('This video has no frames.')
    writer = _writer(dst, info.w, info.h, out_fps, progress, last=last, export=export)
    try:
        for k in range(n_out):
            if progress.cancelled:
                raise Cancelled()
            pos = round(k * info.fps / rate, 6)
            while int(pos) > idx and nxt is not None:
                cur, nxt, idx = nxt, next(frames, None), idx + 1
            t = pos - idx
            writer.write(cur if t < 1e-3 or nxt is None else interp(cur, nxt, t))
            progress.tick()
        writer.close()
    except BaseException:
        writer.abort()
        raise
    finally:
        frames.close()
        source.close()
        nets.release()
    return dst


def encode_pass(ws: Workspace, video: Path, info: MediaInfo, progress, export) -> Path:
    """No pass changed the picture, but the Export choices ask for a new encode."""
    return frame_pass(video, ws.tmp(), info, progress, 'Encoding', lambda f: f, last=True, export=export)


def finish_encode(ws: Workspace, video: Path, job, info: MediaInfo, progress, export) -> Path:
    """Re-encodes only when nothing touched the picture and Export asks for it; the original picture is copied otherwise."""
    if video == job.input and (asks_for_encode(export) or probe(job.input).fps > MAX_FPS + 0.5):
        return encode_pass(ws, video, info, progress, export)
    return video


def _keep_in_colab(out: Path, job) -> str:
    """Also save the finished file into Colab's Files panel (/content) and Drive when mounted: the person can always
    download it from there even if the private tunnel drops during the browser download."""
    if os.name != 'posix' or not Path('/content').exists():
        return ''
    name = f'{safe_base(Path(job.name).stem or "zynk")}_zynk{out.suffix}'
    paths = [Path('/content/ZYNK_Outputs')]
    try:
        drive = Path('/content/drive/MyDrive/ZYNK_Outputs')
        if drive.parent.exists():
            paths.append(drive)
    except Exception:
        pass
    saved = []
    for folder in paths:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / name
            shutil.copy2(out, target)
            saved.append(str(target))
        except Exception:
            pass
    return saved[0] if saved else ''


def save_step(ws: Workspace, video: Path, job, progress, export, stretch: float = 1.0) -> Path:
    """Puts the picture and (Keep the original audio) the source's sound in the chosen container.
    `stretch` > 1 slows the sound to match a slow-motion picture (see media.mux)."""
    progress.step('Saving', 1)
    ws.final = ws.final.with_suffix(container_ext(export, probe(video).codec))
    out = mux(video, job.input, ws.final, export.keep_audio if export else True,
              lambda: progress.note('The sound was converted to AAC because the file type cannot hold the original.'),
              stretch=stretch)
    # A damaged picture is never announced as done. Check the VIDEO stream only: a quirky original audio track copied
    # from the source (odd AAC/Opus timing) must not fail an otherwise playable export.
    try:
        check = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(out), '-map', '0:v:0', '-an', '-f', 'null', '-'],
                               capture_output=True, timeout=600)
        if check.returncode != 0:
            raise JobError('The saved video failed its decode check. Try again with a smaller size.')
    except subprocess.TimeoutExpired:
        raise JobError('The saved video took too long to verify. Try again with a smaller size.') from None
    except OSError:
        pass  # ffmpeg missing here: the writer already encoded it successfully; do not block the Colab Files copy
    colab_path = _keep_in_colab(out, job)
    if colab_path:
        progress.note(f'Saved copy in Colab Files: {colab_path}')
        job.colab_path = colab_path  # surfaced by /api/jobs as colabPath
    progress.tick()
    return out


def fps_target(choice: str, source_fps: float) -> float | None:
    """The frame rate to make, or None when the clip should keep its own (see settings.resolve_fps)."""
    return resolve_fps(choice, source_fps)
