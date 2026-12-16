"""Photos: read with EXIF rotation applied and transparency kept, written as PNG."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .formats import is_image_name
from .jobs import JobError
from .media import MediaInfo

MAX_IMAGE_PIXELS = 50_000_000
TOO_BIG = 'This photo is too big. Use one under 50 megapixels.'
UNREADABLE = 'This file could not be read as a photo.'
_SWAPS = {5, 6, 7, 8}  # EXIF orientations that turn the picture on its side


def is_image(path) -> bool:
    return is_image_name(Path(path).name)


def _open(path) -> Image.Image:
    try:
        im = Image.open(path)
    except Image.DecompressionBombError:  # Pillow's own guard (~179 MP) fires before ours
        raise JobError(TOO_BIG) from None
    except (UnidentifiedImageError, OSError):
        raise JobError(UNREADABLE) from None
    if im.width * im.height > MAX_IMAGE_PIXELS:
        im.close()
        raise JobError(TOO_BIG)
    return im


def image_info(path) -> MediaInfo:
    with _open(path) as im:
        try:
            im.verify()  # catches a truncated or damaged file before a job is queued
        except Exception:
            raise JobError(UNREADABLE) from None
    with _open(path) as im:
        w, h = im.size
        if im.getexif().get(0x0112) in _SWAPS:
            w, h = h, w
    return MediaInfo(w, h, 0.0, 1, 0.0, False, 0, False, False, 'image', image=True)


def read_image(path) -> tuple[np.ndarray, np.ndarray | None]:
    """RGB uint8 at display orientation, and the alpha channel (None when the photo has no transparency)."""
    with _open(path) as im:
        try:
            im = ImageOps.exif_transpose(im)
            im.load()
        except (OSError, SyntaxError, ValueError):
            raise JobError(UNREADABLE) from None
        if im.mode.startswith('I'):  # 16-bit greyscale: Pillow's convert would clip it, so scale it to 8 bits
            deep = np.asarray(im, dtype=np.float64)
            top = 65535.0 if im.mode.startswith('I;16') or deep.max() <= 65535 else float(deep.max())
            im = Image.fromarray((deep * 255 / top).round().clip(0, 255).astype(np.uint8), 'L')
        has_alpha = im.mode in ('RGBA', 'LA', 'PA') or (im.mode == 'P' and 'transparency' in im.info)
        rgba = np.asarray(im.convert('RGBA' if has_alpha else 'RGB'))
    if not has_alpha:
        return np.ascontiguousarray(rgba), None
    alpha = np.ascontiguousarray(rgba[..., 3])
    return np.ascontiguousarray(rgba[..., :3]), (None if alpha.min() == 255 else alpha)


def write_png(path, rgb: np.ndarray, alpha: np.ndarray | None = None) -> Path:
    data = rgb if alpha is None else np.concatenate([rgb, alpha[..., None]], axis=2)
    Image.fromarray(np.ascontiguousarray(data, np.uint8), 'RGB' if alpha is None else 'RGBA').save(path, 'PNG', compress_level=6)
    return Path(path)
