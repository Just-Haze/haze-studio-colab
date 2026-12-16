"""One GPU, one job at a time. Jobs live in memory for the whole Colab session."""
import logging
import queue as _queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from .formats import safe_base

log = logging.getLogger('zynk_studio')
TERMINAL = ('done', 'failed', 'cancelled')
MAX_FINISHED = 50  # finished jobs kept (and their output files); the oldest go first
MAX_FINISHED_BYTES = 20 * 1024 ** 3  # ...and their outputs together stay under this many bytes (the newest result is always kept)
STALL_S = 30 * 60  # a job that has reported no progress at all for this long is stopped (a hung ffmpeg or GPU call)
STALLED = 'This job stopped responding, so it was stopped. Try again, or try a smaller size.'
GENERIC_FAILURE = 'Something went wrong while processing this video. Try again, or try a smaller size.'


class JobError(Exception):
    """A failure whose message is safe and useful to show on the page."""


@dataclass
class Job:
    id: str
    tool: str
    settings: object
    name: str
    input: Path
    output: Path | None = None
    state: str = 'queued'
    step: str = ''
    done: int = 0
    total: int = 0
    message: str = ''
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_requested: bool = False
    file_id: str = ''
    out_width: int | None = None
    out_height: int | None = None
    remove_input: bool = False  # the page asked for the uploaded file to go too once this job is cancelled
    last_activity: float = field(default_factory=time.monotonic)
    notes: list = field(default_factory=list)
    steps_expected: int = 4   # passes this job will run, so the bar is a share of real work (see expected_steps)
    step_index: int = 0       # passes finished so far
    busy: str = ''            # a transient line (a download in progress); cleared when the pass moves on

    @classmethod
    def new(cls, tool, settings, name, input_path):
        return cls(uuid.uuid4().hex, tool, settings, name, Path(input_path))

    @property
    def stage(self) -> str | None:
        return stage_of(self.step) if self.state == 'running' else None

    @property
    def out_name(self) -> str | None:
        return f'{safe_base(self.name)}_zynk{self.output.suffix}' if self.output is not None and self.state == 'done' else None

    def progress(self) -> float:
        if self.state == 'done':
            return 1.0
        if self.state != 'running':
            return 0.0
        raw = overall_progress(self)
        # A safety net only: the bar never walks backwards, whatever a pass reports.
        peak = getattr(self, '_peak', 0.0)
        self._peak = max(peak, raw)
        return self._peak

    def eta_s(self) -> int | None:
        """How long is left, from how fast the bar moved in the last while. None when it has not moved enough to know:
        a first-use download or a long single pass would otherwise print a wild number."""
        if self.state != 'running' or self.started_at is None:
            return None
        p = self.progress()
        if p <= 0.02:
            return None
        now = time.time()
        marks = getattr(self, '_marks', None)
        if marks is None:
            marks = self._marks = []
        if not marks or now - marks[-1][0] >= 1.0:
            marks.append((now, p))
            del marks[:-90]
        recent = [m for m in marks if now - m[0] <= 45]
        if len(recent) < 3 or now - recent[0][0] < 8:
            return None
        dt = now - recent[0][0]
        dp = p - recent[0][1]
        if dp < 0.01:  # not really moving: no honest number to give
            return None
        eta = (1.0 - p) * dt / dp
        return int(max(1, min(eta, 6 * 3600)))

    def to_dict(self) -> dict:
        """The page's view of a job. No paths: the client never learns where anything lives on the VM."""
        out_bytes = None
        if self.output is not None and self.state == 'done':
            try:
                out_bytes = self.output.stat().st_size
            except OSError:
                pass
        took = round(self.finished_at - self.started_at, 1) if self.finished_at and self.started_at else None
        elapsed = None
        if self.started_at is not None:
            elapsed = round((self.finished_at or time.time()) - self.started_at, 1)
        idle = round(max(0.0, time.monotonic() - self.last_activity), 1) if self.state == 'running' else None
        return {
            'id': self.id, 'fileId': self.file_id, 'name': self.name, 'tool': self.tool,
            'settings': self.settings.model_dump() if hasattr(self.settings, 'model_dump') else {},
            'state': self.state, 'stage': self.stage, 'progress': round(self.progress(), 4), 'etaS': self.eta_s(),
            'step': self.step, 'done': self.done, 'total': self.total, 'elapsedS': elapsed, 'idleS': idle,
            'colabPath': getattr(self, 'colab_path', '') if self.state == 'done' else '',
            'outName': self.out_name, 'outBytes': out_bytes,
            'outWidth': self.out_width if self.state == 'done' else None, 'outHeight': self.out_height if self.state == 'done' else None,
            'tookS': took if self.state == 'done' else None,
            'error': self.message if self.state == 'failed' else None,
            'note': self.message if self.state == 'failed' else ' · '.join(self.notes),
            'busy': self.busy if self.state == 'running' else '',
        }


def stage_of(step: str) -> str | None:
    """Which of the page's four stages a tool's step belongs to ('upload' happens in the browser, before a job exists)."""
    s = (step or '').lower()
    if s.startswith('saving'):
        return 'save'
    if 'smooth' in s or 'interpol' in s:
        return 'smooth'
    if s and not s.startswith('reading'):
        return 'upscale'
    return None


# How many passes a tool will run, for the bar. Counted up front from the settings (the file's own size is not known
# here, so a job that ends up not upscaling simply finishes its bar early). Never below 2.
def expected_steps(tool: str, settings, image: bool = False) -> int:
    if tool in ('proteus', 'motion'):
        return 1                                    # one real pass (inference with inline encode); saving is instant
    c = getattr(settings, 'cleanup', None)
    cleaning = bool(c and (getattr(c, 'compression', 0) or getattr(c, 'noise', 0) or getattr(c, 'deblur', 0)))
    if tool == 'glide':
        return 2                                    # smoothing, saving
    if tool in ('topaz', 'proteus'):
        return 2                                    # engine pass, saving
    if tool == 'crisp':
        return 2 + (1 if cleaning else 0)           # upscale, saving (+ cleaning)
    if getattr(settings, 'speed', 'fast') == 'best' and not image:
        return 3 + (1 if getattr(settings, 'fps', 'keep') != 'keep' else 0)
    n = 1                                            # the upscale / resize / sharpening pass
    if cleaning:
        n += 1
    if getattr(settings, 'faces', False):
        n += 1
    if not image and getattr(settings, 'fps', 'keep') != 'keep':
        n += 1
    return n + 1                                     # saving


def overall_progress(job: 'Job') -> float:
    """Where the job is on its bar: the passes it has finished plus how far through the current one it is."""
    if stage_of(job.step) is None:
        # reading/probing is not a pass and must not tick the bar to 50% before the work starts
        return 0.01
    n = max(1, getattr(job, 'steps_expected', 4))
    index = min(max(0, getattr(job, 'step_index', 0)), n - 1)
    frac = min(1.0, job.done / job.total) if job.total else 0.0
    return min(0.99, (index + frac) / n)


def _settled(job: Job) -> bool:
    return job.state in TERMINAL



class Progress:
    def __init__(self, job: Job, notify: Callable[[], None]):
        self._job, self._notify = job, notify

    def step(self, name: str, total: int) -> None:
        # 'Reading ...' is the probe, not a pass: it does not take a slot of its own on the bar.
        if not name.lower().startswith('reading') and name != getattr(self._job, '_last_pass', None):
            if getattr(self._job, '_last_pass', None) is not None:
                self._job.step_index = getattr(self._job, 'step_index', 0) + 1
            self._job._last_pass = name
        self._job.step, self._job.done, self._job.total = name, 0, total
        self._job.busy = ''  # a download line does not carry over into the next pass
        self._job.last_activity = time.monotonic()
        self._notify()

    def tick(self, n: int = 1) -> None:
        self._job.last_activity = time.monotonic()
        self._job.busy = ''  # real progress means the transient download/install line is done
        self._job.done = min(self._job.total, self._job.done + n) if self._job.total else self._job.done + n
        self._notify()

    def note(self, message: str) -> None:
        """Something the page should tell the user (a silent change to their video). Notes add up, once each."""
        if message and message not in self._job.notes:
            self._job.notes.append(message)
        self._job.message = ' · '.join(self._job.notes)
        self._job.last_activity = time.monotonic()
        self._notify()

    def busy(self, message: str) -> None:
        """A line that replaces the one before it (a download or an install in progress), so the page shows movement while
        a step that reports no frames is running. Cleared automatically when the next pass starts."""
        self._job.busy = message
        self._job.last_activity = time.monotonic()  # a slow download is still progress, not a stall
        self._notify()

    @property
    def cancelled(self) -> bool:
        return self._job.cancel_requested


class JobQueue:
    def __init__(self, runner: Callable[[Job, Progress], Path | None], max_finished: int = MAX_FINISHED,
                 max_finished_bytes: int = MAX_FINISHED_BYTES, stall_s: float = STALL_S):
        self._runner = runner
        self.max_finished, self.max_finished_bytes, self.stall_s = max_finished, max_finished_bytes, stall_s
        self.on_cancelled: Callable[[Job], None] | None = None  # runs once a cancel is complete: delete the job's folder here
        self.on_remove: Callable[[Job], None] | None = None  # deletes the job's files; runs for every job forgotten
        self._jobs: dict[str, Job] = {}
        self._pending: _queue.Queue = _queue.Queue()
        self._changed = threading.Condition()
        self._version = 0
        self.on_done: Callable[[Job], None] | None = None  # runs before 'done' is announced (the server measures the output here)
        self._worker: threading.Thread | None = None
        self._ensure_worker()

    def notify(self) -> None:
        self._notify()

    def _notify(self) -> None:
        with self._changed:
            self._version += 1
            self._changed.notify_all()

    def submit(self, job: Job) -> Job:
        self._jobs[job.id] = job
        self._pending.put(job.id)
        self._notify()
        self._ensure_worker()  # a worker that ever died is brought back: a queued job must never wait forever
        return job

    def _ensure_worker(self) -> None:
        worker = getattr(self, '_worker', None)
        if worker is not None and worker.is_alive():
            return
        self._worker = threading.Thread(target=self._work, daemon=True, name='zynk-gpu-worker')
        self._worker.start()

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at)

    def remove(self, job_id: str) -> Job | None:
        """Forgets a finished job (the caller deletes its files). A job still queued or running cannot be removed."""
        job = self._jobs.get(job_id)
        if job is None or job.state not in TERMINAL:
            return None
        self._forget(job)
        self._notify()
        return job

    def _forget(self, job: Job) -> None:
        self._jobs.pop(job.id, None)
        if self.on_remove:
            try:
                self.on_remove(job)
            except Exception:
                log.exception('cleaning up job %s failed', job.id)

    def _prune(self) -> None:
        finished = sorted((j for j in list(self._jobs.values()) if j.state in TERMINAL), key=lambda j: j.finished_at or 0)
        for job in finished[:max(0, len(finished) - self.max_finished)]:
            self._forget(job)
        sizes = {}
        snapshot = list(self._jobs.values())
        for j in snapshot:
            if j.state == 'done' and j.output is not None:
                try:
                    sizes[j.id] = j.output.stat().st_size
                except OSError:
                    pass
        kept = sorted((j for j in snapshot if j.id in sizes and j.id in self._jobs), key=lambda j: j.finished_at or 0)
        total = sum(sizes.values())
        while total > self.max_finished_bytes and len(kept) > 1:  # oldest first; the newest result always stays
            old = kept.pop(0)
            total -= sizes[old.id]
            self._forget(old)

    def cancel(self, job_id: str, remove_input: bool = False) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.state in TERMINAL:
            return False
        job.cancel_requested = True
        job.remove_input = job.remove_input or remove_input
        if job.state == 'queued':
            self._finish(job, 'cancelled')
        self._notify()
        return True

    def _finish(self, job: Job, state: str, message: str | None = None) -> None:
        job.state, job.finished_at = state, time.time()
        if message is not None:
            job.message = message
        if state == 'cancelled' and self.on_cancelled:
            try:
                self.on_cancelled(job)
            except Exception:
                log.exception('cleaning up cancelled job %s failed', job.id)

    def _work(self) -> None:
        while True:
            job_id = self._pending.get()
            job = self._jobs.get(job_id)
            try:
                if job is None or job.state != 'queued':
                    continue
                job.state, job.started_at = 'running', time.time()
                self._notify()
                try:
                    out = self._run_watched(job)
                    if job.cancel_requested:
                        if out is not None:
                            Path(out).unlink(missing_ok=True)
                        self._finish(job, 'cancelled')
                    elif out is None:
                        self._finish(job, 'failed', GENERIC_FAILURE)
                    else:
                        job.output = Path(out)
                        if self.on_done:
                            try:
                                self.on_done(job)  # before 'done', so the page never sees a finished job without its output size
                            except Exception:
                                log.exception('after-job step for %s failed', job.id)
                        self._finish(job, 'done')
                except JobError as e:
                    self._finish(job, 'failed', str(e))
                except Exception:
                    log.exception('job %s failed', job.id)
                    self._finish(job, 'failed', GENERIC_FAILURE)
                self._notify()
                self._prune()
            except BaseException:
                # Nothing a single job does may end this loop: the next job would then wait in the queue forever.
                log.exception('the job worker hit an unexpected error on %s', job_id)
                if job is not None and job.state not in TERMINAL:
                    try:
                        self._finish(job, 'failed', GENERIC_FAILURE)
                        self._notify()
                    except Exception:
                        pass

    def _run_watched(self, job: Job):
        """Runs the tool in its own thread and watches it: no progress for stall_s seconds stops the job (its ffmpeg processes are
        killed, which makes a stuck tool return). A thread that still will not return is left behind and the queue moves on."""
        box: dict = {}

        def target():
            try:
                box['out'] = self._runner(job, box['progress'])
            except BaseException as e:  # handed back to the worker below
                box['err'] = e
        t = threading.Thread(target=target, daemon=True, name=f'zynk-job-{job.id[:8]}')
        job.last_activity = time.monotonic()
        progress = Progress(job, self._notify)
        box['progress'] = progress
        t.start()

        # No synthetic "frames" heart-beat here: it reset last_activity (so a hung job was never stopped) and wrote over
        # the real busy line. The page shows the live frame counter from to_dict (done/total/elapsedS); a job that truly
        # reports nothing (no ticks, no download bytes) for stall_s is stopped below.
        tick = min(1.0, max(0.02, self.stall_s / 4))
        try:
            while t.is_alive():
                t.join(tick)
                if t.is_alive() and time.monotonic() - job.last_activity > self.stall_s:
                    log.error('job %s made no progress for %ss: stopping it', job.id, self.stall_s)
                    job.cancel_requested = True
                    try:
                        from . import media
                        media.kill_children()
                    except Exception:
                        log.exception('killing ffmpeg for %s failed', job.id)
                    t.join(min(30.0, max(0.2, self.stall_s)))
                    raise JobError(STALLED)
        finally:
            job.busy = ''
        if 'err' in box:
            raise box['err']
        return box.get('out')

    def subscribe(self, job_id: str, timeout: float = 30.0) -> Iterator[dict]:
        """Yields the job each time it changes, ending once it is finished."""
        seen = -1
        while True:
            job = self._jobs.get(job_id)
            if job is None:
                return
            with self._changed:
                if self._version == seen and not _settled(job):
                    self._changed.wait(timeout)
                seen = self._version
            yield job.to_dict()
            if _settled(job):
                return
