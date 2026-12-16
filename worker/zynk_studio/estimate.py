"""A rough 'about how long' for the page's run button. These are planning numbers for a T4 at fp16, not promises.

They are stated in the units the work is actually done in: the upscaling net costs its INPUT megapixels (it works at the
small size and shuffles pixels up at the end), while the resize, the sharpening, the face pass and the encoder cost the
OUTPUT megapixels. Quoting the net cost in output megapixels (the first version did) overstated a 4K run by 4-8 times.
"""
import os

from .media import MediaInfo
from .settings import (MAX_FPS, MODEL_SCALE, needed_factor, out_frame_count, output_size, proteus_input_cap,
                       resolve_fps, upscale_model)

# Seconds per input megapixel per frame on a T4 at fp16 with PyTorch. The big residual nets (x4plus / x2plus) cost about
# four times what the compact 'general' net costs.
_NET_S_PER_IN_MP = {'heavy': 0.32, 'compact': 0.10}
_COMPACT = ('general',)
# Seconds per output megapixel per frame for everything that touches the finished frame.
_POST_S_PER_OUT_MP = 0.015       # bicubic blend + unsharp + dehalo + the 8-bit copy out
_FACE_S_PER_OUT_MP = 0.012       # detection on the frame + GFPGAN on its 512 crops
_ENCODE_S_PER_OUT_MP = 0.01
_CLEAN_S_PER_IN_MP = 0.12       # one cleaning pass (FBCNN / SCUNet / NAFNet) at the source size
_SMOOTH_S_PER_OUT_MP = 0.02     # one interpolated frame
_SLOWMO_WORK = 1.5              # extra work per frame when the clip is slowed down (dedupe reads pairs)
_BEST_SPEED_PER_MP = 1.1        # Boost with speed=best (SeedVR2): seconds per output megapixel per frame
_FP32_FACTOR = 1.7              # quality=best runs the nets in fp32
_FIXED_S = 6                    # probe, mux, container work
_PROTEUS_TILE_S = 0.1           # one 256x352 tile through Proteus/Iris (ONNX Runtime, T4, fp16)
_ONNX_POOL = max(1, min(6, int(os.environ.get('ZYNK_ONNX_WORKERS', '4') or 4)))
_MOTION_TILE_S = {'apollo': 0.16, 'chronos': 0.10}  # one tile through the Apollo 8 / Chronos 2 net


def _tiles(w: int, h: int, th: int, tw: int) -> int:
    """Tiles per frame with 64 px overlap (same layout as tools/proteus.py and tools/motion.py)."""
    def starts(length, tile, overlap):
        if length <= tile:
            return 1
        stride = tile - overlap
        n = len(range(0, length - tile + 1, stride))
        if (n - 1) * stride + tile < length:
            n += 1
        return n
    return starts(max(h, th), th, 64) * starts(max(w, tw), tw, 64)


def _proteus_tiles(w: int, h: int) -> int:
    return _tiles(w, h, 256, 352)


def _motion_tiles(model: str, w: int, h: int) -> int:
    if model == 'apollo':
        return _tiles(w, h, 384, 480)
    return _tiles(w, h, 256, 352)


def _model_scale(model: str) -> int:
    return MODEL_SCALE.get(model, 4)


def _input_size(w: int, h: int, final: tuple[int, int], model: str) -> tuple[int, int]:
    """The size the net really reads: common.py keeps its output to at most twice the final size."""
    cap = 2 * min(final) // max(1, _model_scale(model))
    if min(w, h) <= cap:
        return w, h
    f = cap / min(w, h)
    return max(2, round(w * f) // 2 * 2), max(2, round(h * f) // 2 * 2)


def _cleaning_passes(s) -> int:
    c = getattr(s, 'cleanup', None)
    if c is None:
        return 0
    return sum(1 for v in (getattr(c, 'compression', 0), getattr(c, 'noise', 0), getattr(c, 'deblur', 0)) if v)


def _base(info: MediaInfo) -> tuple[float, int]:
    """The clip's rate and frame count as the passes read it (read_step caps a source above MAX_FPS)."""
    if info.image:
        return float(info.fps or 0), 1
    fps = float(info.fps or 0)
    frames = max(1, int(info.frames or 0) or round(fps * info.duration))
    if fps > MAX_FPS + 0.5:
        fps = float(MAX_FPS)
        frames = max(1, int(info.duration * MAX_FPS))
    return fps, frames


def output_plan(tool: str, settings, info: MediaInfo) -> dict:
    """What the job will write: pixel size, frame rate and the real interpolated frame count N + (N-1)(k-1)."""
    if info.image:
        w, h = output_size(info.w, info.h, getattr(settings, 'size', '4K'), getattr(settings, 'scale', 4) or 4, image=True)
        return {'width': w, 'height': h, 'fps': 0.0, 'frames': 1, 'srcFps': 0.0}
    fps, frames = _base(info)
    w, h = info.w, info.h
    if tool in ('boost', 'crisp'):
        w, h = output_size(info.w, info.h, settings.size, settings.scale)
        if tool == 'boost':
            target = resolve_fps(settings.fps, fps)
            if target:
                frames = out_frame_count(frames, fps, target)
                fps = target
    elif tool == 'proteus':
        w, h = info.w * 2, info.h * 2
    else:  # motion (Apollo / Chronos)
        target = resolve_fps(settings.fps, fps)
        out_fps = min(target or fps, MAX_FPS)
        frames = out_frame_count(frames, fps, out_fps, getattr(settings, 'slowmo', 1))
        fps = out_fps
    return {'width': w, 'height': h, 'fps': round(fps, 3), 'frames': frames, 'srcFps': round(float(info.fps or 0), 3)}


def estimate_seconds(tool: str, settings, info: MediaInfo, speedup: float | None = None) -> int:
    """speedup: how many times faster the upscaling net runs on TensorRT than on PyTorch, as measured on a T4 (None = PyTorch)."""
    quality = getattr(settings, 'quality', 'fast')
    src_fps, frames = _base(info)
    src_mp = info.w * info.h / 1e6

    # --- Boost Best: SeedVR2 restores the whole clip on its own ---
    if tool == 'boost' and getattr(settings, 'speed', 'fast') == 'best':
        w, h = output_size(info.w, info.h, settings.size, settings.scale, image=info.image)
        work = frames * (w * h / 1e6) * _BEST_SPEED_PER_MP
        return max(1, round(work * (_FP32_FACTOR if quality == 'best' else 1.0) + _FIXED_S))

    # --- Proteus 4 / Iris 3: the decrypted Topaz ONNX upscalers (2x, tiled, temporal) ---
    if tool == 'proteus':
        out_mp = (info.w * 2) * (info.h * 2) / 1e6
        iw, ih = info.w, info.h
        cap = proteus_input_cap(getattr(settings, 'speed', 'fast'))
        if cap and min(iw, ih) > cap:
            f = cap / min(iw, ih)
            iw, ih = max(2, round(iw * f) // 2 * 2), max(2, round(ih * f) // 2 * 2)
        work = frames * (_proteus_tiles(iw, ih) * _PROTEUS_TILE_S / _ONNX_POOL + out_mp * _ENCODE_S_PER_OUT_MP)
        return max(1, round(work + _FIXED_S))

    # --- Apollo 8 / Chronos 2: the decrypted Topaz ONNX interpolators ---
    if tool == 'motion':
        target = resolve_fps(getattr(settings, 'fps', 'keep'), src_fps) if not info.image else None
        out_fps = min(target or src_fps, MAX_FPS)
        slowmo = getattr(settings, 'slowmo', 1)
        out_frames = out_frame_count(frames, src_fps, out_fps, slowmo) if not info.image else 1
        interpolated = max(0, out_frames - frames)
        model = getattr(settings, 'model', 'apollo')
        work = interpolated * _motion_tiles(model, info.w, info.h) * _MOTION_TILE_S.get(model, 0.15)
        work += out_frames * src_mp * _ENCODE_S_PER_OUT_MP
        return max(1, round(work + _FIXED_S))

    if tool in ('boost', 'crisp'):
        final = output_size(info.w, info.h, settings.size, settings.scale, image=info.image)
        out_mp = final[0] * final[1] / 1e6
        model = upscale_model(getattr(settings, 'style', 'allround'), settings.scale,
                              needed_factor(info.w, info.h, final))
        upscales = final != (info.w, info.h)
        in_w, in_h = _input_size(info.w, info.h, final, model) if upscales else (info.w, info.h)
        in_mp = in_w * in_h / 1e6
        net_k = _NET_S_PER_IN_MP['compact'] if model in _COMPACT else _NET_S_PER_IN_MP['heavy']
        work = 0.0
        if upscales:
            # The compact model can fold 'reduce noise' into its own weights, so that slider costs no extra pass.
            rides = model in _COMPACT and getattr(getattr(settings, 'cleanup', None), 'noise', 0)
            work += frames * in_mp * net_k / (speedup if speedup and speedup > 1.0 else 1.0)
            work += frames * out_mp * _POST_S_PER_OUT_MP
            passes = _cleaning_passes(settings) - (1 if rides else 0)
            work += frames * in_mp * _CLEAN_S_PER_IN_MP * max(0, passes)
        else:
            passes = _cleaning_passes(settings)
            work += frames * src_mp * _CLEAN_S_PER_IN_MP * passes
            if getattr(getattr(settings, 'cleanup', None), 'sharpen', 0) or getattr(getattr(settings, 'cleanup', None), 'dehalo', 0):
                work += frames * out_mp * _POST_S_PER_OUT_MP
        if tool == 'boost' and getattr(settings, 'faces', False):
            work += frames * out_mp * _FACE_S_PER_OUT_MP
        out_frames = frames
        target = resolve_fps(getattr(settings, 'fps', 'keep'), src_fps) if tool == 'boost' and not info.image else None
        if target:
            out_frames = out_frame_count(frames, src_fps, target)
            work += (out_frames - frames) * out_mp * _SMOOTH_S_PER_OUT_MP
        work += out_frames * out_mp * _ENCODE_S_PER_OUT_MP
        return max(1, round(work * (_FP32_FACTOR if quality == 'best' else 1.0) + _FIXED_S))

    # --- Glide: only new frames, at the clip's own size ---
    target = resolve_fps(getattr(settings, 'fps', 'keep'), src_fps) if not info.image else None
    out_fps = min(target or src_fps, MAX_FPS)
    slowmo = getattr(settings, 'slowmo', 1)
    out_frames = out_frame_count(frames, src_fps, out_fps, slowmo) if not info.image else 1
    out_mp = src_mp
    work = out_frames * out_mp * _SMOOTH_S_PER_OUT_MP
    if getattr(settings, 'dedupe', False):
        work *= _SLOWMO_WORK
    work += out_frames * out_mp * _ENCODE_S_PER_OUT_MP
    return max(1, round(work * (_FP32_FACTOR if quality == 'best' else 1.0) + _FIXED_S))
