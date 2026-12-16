"""Export choices -> the final file's encoder. Work files between passes keep media.encoder_args(..., 'work')."""
import functools
import subprocess
from dataclasses import dataclass, field

QUALITIES = ('draft', 'balanced', 'high', 'master')
# CRF (libx264, libx265) or CQ (NVENC) per quality. 'high' is v1's number, so v1's default output is unchanged.
QUALITY = {'libx264': (26, 21, 16, 12), 'libx265': (28, 23, 18, 14), 'nvenc': (30, 24, 18, 14)}
# CPU presets one step faster than v1: a 2x 1080p clip is 2160x3840 and libx265 'medium' on a Colab CPU took 10+ min.
PRESETS = {'libx264': ('ultrafast', 'superfast', 'veryfast', 'fast'), 'libx265': ('ultrafast', 'veryfast', 'fast', 'medium'),
           'nvenc': ('p2', 'p4', 'p5', 'p7')}
PRORES_PROFILE = {'proxy': 0, 'lt': 1, 'standard': 2, 'hq': 3}
TEN_BIT_NOTE = "This session can't write 10-bit, so 8-bit H.265 was used."
# NVENC refuses small frames (about 145x49 for H.264 on Turing); the trial encode proves 256x256, so smaller frames
# use the CPU encoders, which are fast at that size anyway.
NVENC_MIN_SIDE = 256


@dataclass
class Encoder:
    args: list[str]
    pix_fmt: str
    codec: str          # 'h264' | 'hevc' | 'prores'
    ext: str            # the pass file's container: '.mp4', or '.mov' for ProRes
    note: str = ''
    muxer: str = field(init=False)

    def __post_init__(self):
        self.muxer = 'mov' if self.ext == '.mov' else 'mp4'


@functools.lru_cache(maxsize=None)
def encoder_works(name: str, pix_fmt: str, profile: str | None = None) -> bool:
    """A 0.1 s trial encode: the encoder list shows NVENC even with no NVIDIA GPU, and 10-bit needs a 10-bit build."""
    cmd = ['ffmpeg', '-loglevel', 'error', '-protocol_whitelist', 'file', '-f', 'lavfi', '-i', 'color=s=256x256:d=0.1', '-pix_fmt', pix_fmt, '-c:v', name]
    if profile:
        cmd += ['-profile:v', profile]
    if name == 'libx265':
        cmd += ['-x265-params', 'log-level=error']
    return subprocess.run([*cmd, '-f', 'null', '-'], capture_output=True).returncode == 0


def final_encoder(export, w: int, h: int) -> Encoder:
    choice = export.encoder if export else 'auto'
    q = QUALITIES.index(export.quality if export else 'high')
    if choice == 'prores':
        return Encoder(['-c:v', 'prores_ks', '-profile:v', str(PRORES_PROFILE[export.prores]), '-vendor', 'apl0'],
                       'yuv422p10le', 'prores', '.mov')
    if choice == 'auto':
        # H.265 on a CPU at 2160p+ is far too slow for a free Colab session; pick it for UHD only when NVENC can do it.
        choice = 'h265' if min(w, h) >= 2160 and encoder_works('hevc_nvenc', 'yuv420p') else 'h264'
    codec = 'h264' if choice == 'h264' else 'hevc'
    ten, note = choice == 'h265_10', ''
    nvenc_size = min(w, h) >= NVENC_MIN_SIDE
    if ten and not ((nvenc_size and encoder_works('hevc_nvenc', 'p010le', 'main10'))
                    or encoder_works('libx265', 'yuv420p10le', 'main10')):
        ten, note = False, TEN_BIT_NOTE
    profile = ['-profile:v', 'main10'] if ten else []
    tag = ['-tag:v', 'hvc1'] if codec == 'hevc' else []  # QuickTime and iPhones only play hvc1
    nv, nv_pix = f'{codec}_nvenc', 'p010le' if ten else 'yuv420p'
    if nvenc_size and encoder_works(nv, nv_pix, 'main10' if ten else None):
        args = ['-c:v', nv, '-preset', PRESETS['nvenc'][q], '-rc', 'vbr', '-cq', str(QUALITY['nvenc'][q]), '-b:v', '0']
        return Encoder([*args, *profile, *tag], nv_pix, codec, '.mp4', note)
    if codec == 'hevc':
        args = ['-c:v', 'libx265', '-crf', str(QUALITY['libx265'][q]), '-preset', PRESETS['libx265'][q],
                '-x265-params', 'log-level=error']
        return Encoder([*args, *profile, *tag], 'yuv420p10le' if ten else 'yuv420p', codec, '.mp4', note)
    args = ['-c:v', 'libx264', '-crf', str(QUALITY['libx264'][q]), '-preset', PRESETS['libx264'][q]]
    return Encoder(args, 'yuv420p', codec, '.mp4', note)


def container_ext(export, codec: str) -> str:
    """The final file's extension; `codec` is the picture's codec (ProRes goes in MOV when the container is Auto)."""
    c = export.container if export else 'auto'
    if c == 'auto':
        return '.mov' if codec == 'prores' else '.mp4'
    return '.' + c


def asks_for_encode(export) -> bool:
    """A specific encoder or quality means the picture is re-encoded even when no other pass changed it."""
    return bool(export) and (export.encoder != 'auto' or export.quality != 'high')
