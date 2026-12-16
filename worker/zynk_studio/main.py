"""Starts the ZYNK Studio worker on the Colab VM: python -m zynk_studio.main --port 8000
The session token comes from the ZYNK_STUDIO_TOKEN environment variable (never from the command line, which any process can list).
This build runs only the decrypted Topaz ONNX models (Proteus, Iris, Apollo, Chronos) — no PyTorch stack is loaded."""
import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn

from .jobs import JobQueue
from .server import create_app
from .tools import make_runner, validate_job


class Nets:
    """The ONNX tools only need the hidden cache path; the old PyTorch nets/warm-up are gone."""

    def __init__(self, cache: Path):
        self.cache = Path(cache)
        self.report = None
        self.warming = None

    def accel_status(self) -> dict:
        return {'accel': {}, 'tuning': None, 'speedup': {}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8000)
    # Hidden scratch paths outside /content: Colab's file browser only lists /content, so neither the code nor the
    # cached components show up there.
    p.add_argument('--work', default='/tmp/.zynk-work')
    p.add_argument('--cache', default='/tmp/.zynk-cache')
    a = p.parse_args()
    token = os.environ.get('ZYNK_STUDIO_TOKEN', '')
    if len(token) < 20:
        sys.exit('ZYNK_STUDIO_TOKEN is missing or too short.')
    logging.basicConfig(level=logging.INFO)
    nets = Nets(Path(a.cache))
    app = create_app(JobQueue(make_runner(nets)), Path(a.work), token)
    app.state.validate_job = validate_job
    app.state.accel_status = nets.accel_status
    app.state.warming = lambda: None
    # 127.0.0.1 only: the tunnel is the only way in, and it needs the token.
    uvicorn.run(app, host='127.0.0.1', port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
