"""GPU memory helpers shared by every tool."""
from typing import Callable, TypeVar

T = TypeVar('T')
TILE_SIZES = (None, 512, 256)


class GpuOutOfMemory(Exception):
    """Raised by a net when the GPU ran out of memory for this frame and tile size."""


class DowngradeNeeded(Exception):
    """Even the smallest tile did not fit: the caller should make a smaller video."""


def with_oom_retry(fn: Callable[[int | None], T], tile_sizes=TILE_SIZES) -> T:
    for tile in tile_sizes:
        try:
            return fn(tile)
        except GpuOutOfMemory:
            free_memory()
    raise DowngradeNeeded()


class TileState:
    """Remembers the tile size that worked, so later frames start there."""

    def __init__(self, tile_sizes=TILE_SIZES):
        self._sizes = list(tile_sizes)

    def run(self, fn: Callable[[int | None], T]) -> T:
        while self._sizes:
            try:
                return fn(self._sizes[0])
            except GpuOutOfMemory:
                free_memory()
                self._sizes.pop(0)
        raise DowngradeNeeded()


def free_memory() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
