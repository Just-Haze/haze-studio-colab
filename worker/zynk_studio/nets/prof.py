"""A per-stage clock for the T4 bench (and only for it: nothing in the worker turns it on)."""
import time
from contextlib import contextmanager


class StageClock:
    """Adds up the time of named stages. sync() is called before and after each stage (torch.cuda.synchronize on the GPU) so work
    the GPU queued is counted in the stage that queued it, not the next one."""

    def __init__(self, clock=time.perf_counter, sync=lambda: None):
        self._clock, self._sync = clock, sync
        self.total: dict[str, float] = {}
        self.frames = 0

    @contextmanager
    def stage(self, name: str):
        self._sync()
        t0 = self._clock()
        try:
            yield
        finally:
            self._sync()
            self.total[name] = self.total.get(name, 0.0) + (self._clock() - t0)

    def frame_done(self) -> None:
        self.frames += 1

    def ms_per_frame(self) -> dict[str, float]:
        n = max(1, self.frames)
        return {k: round(v * 1000 / n, 1) for k, v in self.total.items()}

    def slowest(self) -> str | None:
        return max(self.total, key=self.total.get) if self.total else None


@contextmanager
def stage(clock, name: str):
    if clock is None:
        yield
    else:
        with clock.stage(name):
            yield


def top_ops(rows, n: int = 5):
    """[(op name, microseconds)] -> the n biggest as (name cut to 40 characters, percent of the total, 1 decimal)."""
    total = sum(t for _, t in rows) or 1.0
    return [(name[:40], round(100.0 * t / total, 1)) for name, t in sorted(rows, key=lambda r: -r[1])[:n]]
