"""Sends each job to its tool (the decrypted Topaz ONNX models: Proteus/Iris upscale, Apollo/Chronos motion)."""
from ..jobs import JobError
from ..media import probe
from .motion import run_motion
from .proteus import run_proteus

TOOLS = {'proteus': run_proteus, 'motion': run_motion}


def register(name, fn):
    TOOLS[name] = fn


def make_runner(nets):
    def run(job, progress):
        return TOOLS[job.tool](job, progress, nets)
    return run


def validate_job(job) -> str | None:
    """A plain reason to refuse the upload, or None."""
    try:
        info = probe(job.input)
    except JobError as e:
        return str(e)
    if info.image:
        return 'ZYNK works on videos here (Proteus, Iris, Apollo, Chronos).'
    if job.tool == 'motion':
        s = job.settings
        if s.fps == 'keep' and int(s.slowmo or 1) == 1:
            return 'Nothing to change: pick a higher frame rate or slow motion.'
    return None
