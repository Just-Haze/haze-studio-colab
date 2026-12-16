"""Video in and out with ffmpeg pipes. Frames are RGB uint8 at display orientation."""
import functools
import json
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator, Literal

import numpy as np

from .jobs import JobError

HDR_TRANSFERS = {'smpte2084', 'arib-std-b67'}
TONEMAP = ('zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,'
           'tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv')


_PROCS: set = set()
_PROCS_LOCK = threading.Lock()


def track(p):
    """Remembers a running ffmpeg so a stalled job can have it killed (kill_children)."""
    with _PROCS_LOCK:
        _PROCS.add(p)
    return p


def untrack(p) -> None:
    with _PROCS_LOCK:
        _PROCS.discard(p)


def kill_children() -> int:
    with _PROCS_LOCK:
        procs = list(_PROCS)
    n = 0
    for p in procs:
        if p.poll() is None:
            try:
                p.kill()
                n += 1
            except OSError:
                pass
    return n


@dataclass
class MediaInfo:
    w: int
    h: int
    fps: float
    frames: int
    duration: float
    has_audio: bool
    rotation: int
    hdr: bool
    vfr: bool
    codec: str = ''
    image: bool = False


def _rate(s: str | None) -> Fraction:
    try:
        f = Fraction(s or '0')
        return f if f > 0 else Fraction(0)
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def probe(path) -> MediaInfo:
    from .images import image_info, is_image  # photos: size after EXIF rotation, read with Pillow
    if is_image(path):
        return image_info(path)
    try:
        r = subprocess.run(['ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-show_streams', '-show_format', '-of', 'json', str(path)],
                           capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.SubprocessError):
        raise JobError('This file could not be read. Try again, or use another file.') from None
    if r.returncode != 0:
        raise JobError('This file could not be read as a video.')
    data = json.loads(r.stdout)
    streams = data.get('streams', [])
    v = next((s for s in streams if s.get('codec_type') == 'video' and not s.get('disposition', {}).get('attached_pic')), None)
    if v is None:
        raise JobError('This file has no video in it.')
    rotation = 0
    for sd in v.get('side_data_list', []) or []:
        if 'rotation' in sd:
            rotation = int(round(float(sd['rotation'])))
    rotation = rotation or int(v.get('tags', {}).get('rotate', 0) or 0)
    w, h = int(v['width']), int(v['height'])
    if abs(rotation) % 180 == 90:
        w, h = h, w
    real, avg = _rate(v.get('r_frame_rate')), _rate(v.get('avg_frame_rate'))
    vfr = bool(real and avg and abs(float(real) - float(avg)) > 0.01 * float(real))
    fps_frac = avg or real or Fraction(30)
    fps = round(float(fps_frac), 3)
    duration = float(v.get('duration') or data.get('format', {}).get('duration') or 0)
    frames = int(v.get('nb_frames') or 0) or round(duration * fps)
    hdr = v.get('color_transfer') in HDR_TRANSFERS or any('dovi' in str(sd).lower() for sd in v.get('side_data_list', []) or [])
    has_audio = any(s.get('codec_type') == 'audio' for s in streams)
    return MediaInfo(w, h, fps, frames, duration, has_audio, rotation, hdr, vfr, v.get('codec_name', ''))


def _filters(info: MediaInfo, size: tuple[int, int] | None) -> str:
    parts = []
    if info.hdr:
        parts.append(TONEMAP)
    parts.append(f'fps={info.fps}')  # constant rate on every ffmpeg version (-fps_mode needs 5.1+)
    if size:
        parts.append(f'scale={size[0]}:{size[1]}:flags=lanczos')
    parts.append('format=rgb24')
    return ','.join(parts)


def read_frames(path, info: MediaInfo, size: tuple[int, int] | None = None) -> Iterator[np.ndarray]:
    w, h = size or (info.w, info.h)
    cmd = ['ffmpeg', '-loglevel', 'error', '-protocol_whitelist', 'file', '-i', str(path), '-map', '0:v:0', '-vf', _filters(info, size),
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    # stderr is never left in a pipe: a damaged clip can print more than a pipe holds and stall ffmpeg.
    p = track(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
    n = w * h * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.kill() if p.poll() is None else None
        p.wait()
        untrack(p)


@functools.lru_cache(maxsize=None)
def _nvenc_works(encoder: str) -> bool:
    r = subprocess.run(['ffmpeg', '-loglevel', 'error', '-protocol_whitelist', 'file', '-f', 'lavfi', '-i', 'color=s=256x256:d=0.1', '-c:v', encoder, '-f', 'null', '-'],
                       capture_output=True)
    return r.returncode == 0


NVENC_MIN_SIDE = 256  # NVENC refuses small frames; the trial encode proves 256x256


def encoder_args(codec: Literal['h264', 'hevc'], quality: Literal['final', 'work'] = 'final',
                 size: tuple[int, int] | None = None) -> list[str]:
    """'work' is for the temporary files between passes: near-lossless and fast. `size` is the encoded frame."""
    nv = f'{codec}_nvenc'
    if (size is None or min(size) >= NVENC_MIN_SIDE) and _nvenc_works(nv):
        tag = ['-tag:v', 'hvc1'] if codec == 'hevc' else []  # QuickTime and iPhones only play hvc1
        return ['-c:v', nv, '-preset', 'p5' if quality == 'final' else 'p2', '-rc', 'vbr', '-cq', '18' if quality == 'final' else '10', '-b:v', '0', *tag]
    if codec == 'hevc':
        return ['-c:v', 'libx265', '-crf', '18', '-preset', 'medium', '-x265-params', 'log-level=error', '-tag:v', 'hvc1']
    if quality == 'work':
        return ['-c:v', 'libx264', '-crf', '8', '-preset', 'veryfast']
    return ['-c:v', 'libx264', '-crf', '16', '-preset', 'medium']


class FrameWriter:
    def __init__(self, path, w: int, h: int, fps: float, codec: Literal['h264', 'hevc'] = 'h264',
                 quality: Literal['final', 'work'] = 'final', out_size: tuple[int, int] | None = None, encoder=None):
        """w x h is the frames written; out_size, when set, is what ffmpeg resizes them to (Lanczos).
        `encoder` (an encode.Encoder) replaces codec/quality for the final file: its args, pixel format and container."""
        self.path = Path(path)
        ow, oh = out_size or (w, h)
        pix = encoder.pix_fmt if encoder else 'yuv420p'
        args = [*encoder.args, '-f', encoder.muxer] if encoder else encoder_args(codec, quality, (ow, oh))
        # Explicit BT.709 conversion: older ffmpeg converts with BT.601 by default and only tags 709.
        vf = f'scale={ow}:{oh}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format={pix}'
        cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-protocol_whitelist', 'file,pipe,fd', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
               '-vf', vf, *args, '-color_primaries', 'bt709', '-color_trc', 'bt709',
               '-colorspace', 'bt709', '-an', str(self.path)]
        self._log = tempfile.TemporaryFile()
        self._p = track(subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._log))
        self._shape = (h, w, 3)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self._shape:
            raise ValueError(f'frame {frame.shape} != {self._shape}')
        self._p.stdin.write(np.ascontiguousarray(frame, np.uint8).reshape(-1).data)  # the frame's own memory, no copy

    def close(self) -> None:
        self._p.stdin.close()
        code = self._p.wait()
        untrack(self._p)
        self._log.seek(0)
        err = self._log.read().decode(errors='replace')
        self._log.close()
        if code != 0:
            raise JobError('Saving the video failed.') from RuntimeError(err)

    def abort(self) -> None:
        self._p.kill()
        self._p.wait()
        untrack(self._p)
        self._log.close()
        self.path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.abort() if exc_type else self.close()


def atempo_chain(factor: float) -> str:
    """ffmpeg atempo filter chain for stretching the sound by `factor` (each atempo accepts 0.5–100).
    Slow motion 2x → atempo=0.5; 8x → atempo=0.5,atempo=0.25; the sound ends up as long as the slowed picture."""
    parts: list[str] = []
    f = float(factor)
    while f < 0.5 - 1e-9:
        parts.append('atempo=0.5')
        f /= 0.5
    parts.append(f'atempo={f:.6g}')
    return ','.join(parts)


def mux(video: Path, source: Path, out: Path, keep_sound: bool, on_sound_converted: Callable[[], None] | None = None,
        stretch: float = 1.0) -> Path:
    """Puts the picture of `video` and (optionally) the sound of `source` in `out`'s container (MP4, MOV or MKV).
    `stretch` > 1 slows the sound down to match a slowed picture (slow motion), padded so the picture is never cut."""
    base = ['ffmpeg', '-loglevel', 'error', '-y', '-protocol_whitelist', 'file', '-i', str(video), '-protocol_whitelist', 'file', '-i', str(source), '-map', '0:v:0']
    quicktime = Path(out).suffix.lower() in ('.mp4', '.mov', '.m4v')
    tag = ['-tag:v', 'hvc1'] if quicktime and probe(video).codec == 'hevc' else []  # QuickTime and iPhones only play hvc1
    tail = [*tag, *(['-movflags', '+faststart'] if quicktime else [])]
    slowed = stretch and abs(float(stretch) - 1.0) > 0.001
    if keep_sound and slowed:
        # Slow motion: stretch the sound with atempo, then pad it so -shortest ends on the picture, not on the audio.
        af = atempo_chain(1.0 / float(stretch)) + ',apad'
        r = subprocess.run([*base, '-map', '1:a?', '-c:v', 'copy', '-af', af, '-c:a', 'aac', '-b:a', '256k', *tail, '-shortest', str(out)], capture_output=True)
    elif keep_sound:
        # Never pass -shortest when just copying the original sound: AAC priming offsets make ffmpeg trim the video
        # (a 5-frame clip came out with 1-3 frames, which players report as a damaged file).
        r = subprocess.run([*base, '-map', '1:a?', '-c', 'copy', *tail, str(out)], capture_output=True)
        if r.returncode != 0:  # an audio codec MP4 cannot carry: re-encode just the sound
            if on_sound_converted:
                on_sound_converted()
            r = subprocess.run([*base, '-map', '1:a?', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', *tail, str(out)], capture_output=True)
    else:
        r = subprocess.run([*base, '-c', 'copy', *tail, str(out)], capture_output=True)
    if r.returncode != 0:
        raise JobError('Saving the video failed.')
    return Path(out)
