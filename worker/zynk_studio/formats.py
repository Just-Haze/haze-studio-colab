"""The file types ZYNK Studio takes (imports nothing of ours, so every module can use it)."""
import re
from pathlib import PurePath

VIDEO_EXTS = {'.mp4', '.mov', '.m4v', '.webm', '.mkv'}
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp'}


def is_image_name(name) -> bool:
    return PurePath(str(name)).suffix.lower() in IMAGE_EXTS


def safe_base(name: str) -> str:
    """A file name's base, safe to use in any folder (no path parts, no odd characters, at most 80 characters)."""
    base = PurePath(str(name).replace('\\', '/')).name
    base = base.rsplit('.', 1)[0] if '.' in base else base
    base = re.sub(r'[^\w\- ]+', '_', base).strip(' ._') or 'video'
    return base[:80]
