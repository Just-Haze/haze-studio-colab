"""The picture chain Boost Fast and Crisp share: clean-up, upscale with finishing, faces."""
import cv2

from ..gpu import DowngradeNeeded, GpuOutOfMemory, TileState
from ..images import read_image, write_png
from ..jobs import JobError
from ..media import MediaInfo, probe
from ..settings import MODEL_SCALE, needed_factor, output_size, upscale_model
from .common import Cancelled, frame_pass, upscale_pass

CLEAN_OOM = 'Not enough GPU memory to clean this video. Lower the clean-up sliders or pick a smaller size.'
PHOTO_OOM = 'Not enough GPU memory for this photo. Try 2x or a smaller photo.'


def wants_faces(s) -> bool:
    return bool(getattr(s, 'faces', False)) or s.style == 'faces'


def face_weight(s) -> float:
    d = s.cleanup.detail
    return round(0.6 + 0.4 * d / 100, 3) if s.style == 'faces' else round(0.3 + 0.5 * d / 100, 3)


def restore_video(ws, job, info: MediaInfo, progress, nets, s, *, last: bool, export=None):
    """Runs the passes the settings need; the final one (when `last`) writes the final-quality file.
    Order: Cleaning (source size) -> Upscaling / Resizing with Sharpen and Dehalo (or Sharpening alone) -> Fixing faces.
    Sharpening before faces keeps GFPGAN's faces from being sharpened twice."""
    c, faces = s.cleanup, wants_faces(s)
    out = output_size(info.w, info.h, s.size, s.scale)
    resizes = out != (info.w, info.h)
    model = upscale_model(s.style, s.scale, needed_factor(info.w, info.h, out))
    noise_in_upscale = noise_rides(model, min(out) > min(info.w, info.h), c.noise)
    finishes_alone = c.finishing and not resizes
    video = job.input
    if cleaning_needed(c, noise_in_upscale):
        clean, tiles = nets.cleaner(c.compression, 0 if noise_in_upscale else c.noise, c.deblur), TileState()
        try:
            video = frame_pass(video, ws.tmp(), info, progress, 'Cleaning', lambda f: tiles.run(lambda t: clean(f, t)),
                               last=last and not (resizes or finishes_alone or faces), export=export)
        except DowngradeNeeded:
            raise JobError(CLEAN_OOM) from None
        finally:
            nets.release()
        info = probe(video)
    if resizes:
        video, ran = upscale_pass(ws, video, info, s.size, s.scale, progress, nets, model, c,
                                  last=last and not faces, export=export, noise=c.noise if noise_in_upscale else 0)
        if ran:
            info = probe(video)
    elif finishes_alone:
        fin = nets.finisher(c.sharpen, c.dehalo)
        try:
            video = frame_pass(video, ws.tmp(), info, progress, 'Sharpening', fin, last=last and not faces, export=export)
        finally:
            nets.release()
        info = probe(video)
    if faces:
        fix = nets.face_fixer(face_weight(s))
        try:
            video = frame_pass(video, ws.tmp(), info, progress, 'Fixing faces', fix, last=last, export=export)
        finally:
            nets.release()
        info = probe(video)
    return video, info


def noise_rides(model: str, upscales: bool, noise: int) -> bool:
    """Reduce noise costs nothing extra when the compact model upscales: it is blended with its denoising twin."""
    return bool(noise) and upscales and model == 'general'


def cleaning_needed(c, noise_in_upscale: bool) -> bool:
    return bool(c.compression or c.deblur or (c.noise and not noise_in_upscale))


def _resize(a, size):
    h, w = a.shape[:2]
    return a if (w, h) == size else cv2.resize(a, size, interpolation=cv2.INTER_LANCZOS4 if size[0] > w else cv2.INTER_AREA)


def restore_image(ws, job, info: MediaInfo, progress, nets, s):
    """The same chain on one photo, in memory: Cleaning -> Upscaling / Resizing / Sharpening -> Fixing faces -> PNG.
    Transparency is kept: the colour goes through the models, the alpha channel is resized with Lanczos."""
    rgb, alpha = read_image(job.input)
    c, faces = s.cleanup, wants_faces(s)
    w, h = rgb.shape[1], rgb.shape[0]
    final = output_size(w, h, s.size, s.scale, image=True)
    model = upscale_model(s.style, s.scale, needed_factor(w, h, final))
    noise_in_upscale = noise_rides(model, final[0] > w, c.noise)

    def step(name, fn):
        if progress.cancelled:
            raise Cancelled()
        progress.step(name, 1)
        try:
            out = fn()
        except (DowngradeNeeded, GpuOutOfMemory):
            raise JobError(PHOTO_OOM) from None
        finally:
            nets.release()
        progress.tick()
        return out

    if cleaning_needed(c, noise_in_upscale):
        clean, tiles = nets.cleaner(c.compression, 0 if noise_in_upscale else c.noise, c.deblur), TileState()
        rgb = step('Cleaning', lambda: tiles.run(lambda t: clean(rgb, t)))
    if final[0] > w:
        def upscale():
            up = nets.upscaler(model, c.detail, c.sharpen, c.dehalo, noise=c.noise if noise_in_upscale else 0)
            cap = 2 * min(final) // getattr(up, 'scale', MODEL_SCALE.get(model, 4))
            src = rgb if min(w, h) <= cap else _resize(rgb, (max(2, round(w * cap / min(w, h))), max(2, round(h * cap / min(w, h)))))
            tiles = TileState()
            return _resize(tiles.run(lambda t: up(src, t)), final)
        rgb = step('Upscaling', upscale)
    elif final != (w, h):
        fin = nets.finisher(c.sharpen, c.dehalo) if c.finishing else (lambda f: f)
        rgb = step('Resizing', lambda: fin(_resize(rgb, final)))
    elif c.finishing:
        fin = nets.finisher(c.sharpen, c.dehalo)
        rgb = step('Sharpening', lambda: fin(rgb))
    if faces:
        fix = nets.face_fixer(face_weight(s))
        rgb = step('Fixing faces', lambda: fix(rgb))
    if alpha is not None:
        alpha = _resize(alpha, final)
    progress.step('Saving', 1)
    ws.final = ws.final.with_suffix('.png')
    out = write_png(ws.final, rgb, alpha)
    progress.tick()
    return out
