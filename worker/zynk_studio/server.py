"""The ZYNK Studio web server. Binds to 127.0.0.1; Colab's proxy is the only way in."""
import base64
import binascii
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np
from fastapi import Body, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.cors import CORSMiddleware

from . import VERSION, uploads
from .auth import ALLOWED_ORIGIN_REGEX, ALLOWED_ORIGINS, MIN_TOKEN_LENGTH, RequireToken
from .auto import analyze
from .estimate import estimate_seconds, output_plan
from .guard import Guard
from .jobs import Job, JobQueue, expected_steps
from .media import probe as real_probe
from .settings import TOOL_NAMES, parse_settings
from .tickets import Tickets
from .tools.onnx_common import runtime_info



def _default_status() -> dict:
    """The GPU, as the page shows it. Memory is in MB."""
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            return {'name': torch.cuda.get_device_name(0), 'memTotalMb': round(total / 2**20), 'memUsedMb': round((total - free) / 2**20)}
    except Exception:
        pass
    return {'name': None, 'memTotalMb': 0, 'memUsedMb': 0}


def _err(code: str, message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({'error': code, 'message': message}, status_code=status)


def _bad(message: str, code: int = 400) -> JSONResponse:
    return _err('bad_request', message, code)


WRITE_BATCH = 4 * 1024 * 1024
ANALYZE_MAX_FRAMES = 12
ANALYZE_MAX_SIDE = 1024
BAD_FRAMES = 'Those frames could not be read.'


def _lumas(body) -> tuple[list[np.ndarray], int, int]:
    """The page's native-resolution luma crops for Auto. Raises ValueError on anything unexpected."""
    if not isinstance(body, dict) or not isinstance(body.get('frames'), list):
        raise ValueError
    w, h, frames = body.get('w'), body.get('h'), body['frames']
    if not (isinstance(w, int) and isinstance(h, int) and 0 < w <= 16384 and 0 < h <= 16384):
        raise ValueError
    if not 1 <= len(frames) <= ANALYZE_MAX_FRAMES:
        raise ValueError
    out = []
    for f in frames:
        fw, fh, data = (f.get('w'), f.get('h'), f.get('data')) if isinstance(f, dict) else (None, None, None)
        if not (isinstance(fw, int) and isinstance(fh, int) and 8 <= fw <= ANALYZE_MAX_SIDE and 8 <= fh <= ANALYZE_MAX_SIDE
                and isinstance(data, str) and len(data) <= 4 * ANALYZE_MAX_SIDE ** 2 // 3 + 4):
            raise ValueError
        raw = base64.b64decode(data, validate=True)
        if len(raw) != fw * fh:
            raise ValueError
        out.append(np.frombuffer(raw, np.uint8).reshape(fh, fw))
    return out, w, h


def _tuning(t) -> dict | None:
    """{model, pct} while an engine is being built for this GPU, else None. Only those two fields ever leave."""
    if not isinstance(t, dict) or not isinstance(t.get('model'), str):
        return None
    pct = t.get('pct')
    return {'model': t['model'][:60], 'pct': max(0, min(100, int(pct))) if isinstance(pct, (int, float)) else 0}


def create_app(queue: JobQueue, work_dir: Path, token: str, status: Callable[[], dict] = _default_status,
               probe: Callable = real_probe, chunk_size: int = uploads.CHUNK_SIZE, max_body: int = uploads.MAX_BODY,
               max_file: int = uploads.MAX_FILE, max_open: int = uploads.MAX_OPEN, tickets: Tickets | None = None,
               clock: Callable[[], float] = time.monotonic, free_space: Callable[[], int] | None = None,
               sync_limit: int = uploads.SYNC_LIMIT) -> FastAPI:
    if not isinstance(token, str) or len(token) < MIN_TOKEN_LENGTH:
        raise ValueError('The session token is missing or too short.')
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    store = uploads.UploadStore(work_dir, chunk_size, max_body, max_file, max_open, probe, clock, free_space, sync_limit)
    tickets = tickets or Tickets()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # Added first = innermost: Guard (body cap, JSON 500s), then the token check. CORS goes outside the token check so a 401 still carries the headers the page needs to read it.
    app.add_middleware(Guard)
    seen: dict = {'at': None}
    app.add_middleware(RequireToken, token=token, on_auth=lambda: seen.update(at=clock()))
    app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_origin_regex=ALLOWED_ORIGIN_REGEX,
                       allow_methods=['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'], allow_headers=['Authorization', 'Content-Type'],
                       expose_headers=['Content-Disposition', 'Content-Length', 'Accept-Ranges', 'Content-Range'], max_age=600)

    def measure_output(job: Job) -> None:
        """Runs before 'done' is announced: the page gets the size of what was made."""
        try:
            info = probe(job.output)
            job.out_width, job.out_height = info.w, info.h
        except Exception:
            pass
    queue.on_done = measure_output

    def delete_job_files(job: Job) -> None:
        tickets.revoke_job(job.id)
        for p in (job.output, job.input):
            if p is not None and str(p) != '.':
                Path(p).unlink(missing_ok=True)
        shutil.rmtree(work_dir / 'jobs' / job.id, ignore_errors=True)
    queue.on_remove = delete_job_files

    def cancelled_job(job: Job) -> None:
        """A cancel is complete: its folder and output go now (the record stays so the page sees 'cancelled'), and the uploaded
        file too when the page asked for that."""
        delete_job_files(job)
        if job.remove_input and job.file_id:
            try:
                store.delete_file(job.file_id, lambda fid: False)
            except uploads.UploadError:
                pass
    queue.on_cancelled = cancelled_job

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request, exc):
        codes = {404: 'not_found', 405: 'method_not_allowed'}
        return _err(codes.get(exc.status_code, 'error'), 'That is not available.' if exc.status_code == 404 else 'Not allowed.', exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request, exc):
        return _bad('That request could not be read.')

    def accel_report() -> dict:
        """Which path each tool is on, the engine being built right now and how much faster TensorRT measured: from the nets."""
        hook = getattr(app.state, 'accel_status', None)
        try:
            r = hook() if hook else {}
            return {'accel': dict(r.get('accel') or {}), 'tuning': r.get('tuning'), 'speedup': dict(r.get('speedup') or {})}
        except Exception:
            return {'accel': {}, 'tuning': None, 'speedup': {}}

    @app.get('/api/status')
    def get_status():
        jobs = queue.list()
        last = seen['at']
        report = accel_report()
        warm = getattr(app.state, 'warming', None)
        try:
            warming = warm() if warm else None
        except Exception:
            warming = None
        if isinstance(warming, dict):
            warming = {'done': int(warming.get('done', 0)), 'total': int(warming.get('total', 0)),
                       'pct': max(0, min(100, int(warming.get('pct', 0)))),
                       'model': str(warming.get('model') or '')[:60],
                       'mb': round(int(warming.get('fetched', 0)) / 2 ** 20)}
        else:
            warming = None
        return {'version': VERSION, 'gpu': status(), 'uptimeS': round(time.time() - started), 'tools': list(TOOL_NAMES),
                'onnx': runtime_info(),
                'proteus': {'available': True, 'models': ['proteus', 'iris'], 'scale': 2},
                'motion': {'available': True, 'models': ['apollo', 'chronos']},
                'accel': {t: report['accel'].get(t) if report['accel'].get(t) in ('tensorrt', 'torch') else 'torch' for t in TOOL_NAMES},
                'tuning': _tuning(report['tuning']), 'warming': warming,
                'connected': last is not None, 'lastSeenS': None if last is None else round(max(0.0, clock() - last), 1),
                'jobs': {'running': sum(j.state == 'running' for j in jobs), 'queued': sum(j.state == 'queued' for j in jobs),
                         'done': sum(j.state == 'done' for j in jobs)}}

    # --- uploads ---------------------------------------------------------------------------------------------------
    @app.post('/api/uploads')
    def start_upload(body=Body(None)):
        if not isinstance(body, dict):
            return _bad('Tell us the file name and its size.')
        try:
            uid = store.create(body.get('name'), body.get('size'))
        except uploads.UploadError as e:
            return _err(e.code, e.message, e.status)
        return {'id': uid, 'chunkSize': store.chunk_size}

    @app.put('/api/uploads/{upload_id}/{index}')
    async def put_chunk(upload_id: str, index: str, request: Request):
        try:
            if not (index.isascii() and index.isdecimal()) or len(index) > 9:
                raise uploads.UploadError(400, 'bad_chunk', 'That piece does not belong to this file.')
            i = int(index)
            expected = store.expected_length(upload_id, i)
            declared = request.headers.get('content-length')
            if declared is not None and declared.isdigit() and int(declared) > store.max_body:
                raise uploads.UploadError(413, 'too_large', 'That piece is too big. Send smaller pieces.')
            tmp = store.temp_path(upload_id, i)
            limit = min(expected, store.max_body)  # stop reading the moment the piece is longer than it may be
            received = 0
            try:
                with tmp.open('wb') as out:
                    pending: list[bytes] = []
                    held = 0
                    async for block in request.stream():
                        received += len(block)
                        if received > limit:
                            raise uploads.UploadError(413, 'too_large', 'That piece is too big. Send smaller pieces.')
                        pending.append(block)
                        held += len(block)
                        if held >= WRITE_BATCH:  # disk writes run in the thread pool: they never stall the other routes
                            await run_in_threadpool(out.writelines, pending)
                            pending, held = [], 0
                    if pending:
                        await run_in_threadpool(out.writelines, pending)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            return {'received': await run_in_threadpool(store.commit, upload_id, i, tmp, received)}
        except uploads.UploadError as e:
            return _err(e.code, e.message, e.status)

    @app.post('/api/uploads/{upload_id}/finish')
    def finish_upload(upload_id: str):
        """200 {state:'ready', ...file} when done at once, 202 {state:'assembling'} when it continues in the background."""
        try:
            r = store.finish(upload_id)
        except uploads.UploadError as e:
            return _err(e.code, e.message, e.status)
        return JSONResponse(r, status_code=202 if r.get('state') == 'assembling' else 200)

    @app.get('/api/uploads/{upload_id}')
    def upload_status(upload_id: str):
        try:
            return store.status(upload_id)
        except uploads.UploadError as e:
            return _err(e.code, e.message, e.status)

    @app.delete('/api/uploads/{upload_id}')
    def abort_upload(upload_id: str):
        try:
            store.abort(upload_id)
        except uploads.UploadError as e:
            return _err(e.code, e.message, e.status)
        return Response(status_code=204)

    @app.delete('/api/files/{file_id}')
    def delete_file(file_id: str):
        busy = lambda fid: any(j.file_id == fid and j.state in ('queued', 'running') and not j.cancel_requested for j in queue.list())
        try:
            store.delete_file(file_id, busy)
        except uploads.UploadError as e:
            return _err(e.code, e.message, e.status)
        return Response(status_code=204)

    # --- settings and jobs -----------------------------------------------------------------------------------------
    @app.post('/api/analyze')
    def analyze_frames(body=Body(None)):
        """Auto: a few luma crops from the page (they never leave this Colab session) -> slider values."""
        try:
            lumas, w, h = _lumas(body)
        except (ValueError, TypeError, binascii.Error):
            return _bad(BAD_FRAMES)
        return analyze(lumas, w, h)

    @app.post('/api/check-settings')
    def check_settings(body=Body(None)):
        """Checks a preset with the same validator the jobs use. With a fileId it also says about how long it would take."""
        if not isinstance(body, dict) or not isinstance(body.get('settings'), dict) or not isinstance(body.get('tool'), str):
            return _bad('That preset could not be read.')
        try:
            parsed = parse_settings(body['tool'], body['settings'])
        except ValueError as e:
            return _err('bad_settings', str(e))
        stored = store.file(body.get('fileId'))
        estimate = None
        plan = None
        if stored is not None:
            try:
                info = probe(stored.path)
                plan = output_plan(body['tool'], parsed, info)
                report = accel_report()
                boost = report['speedup'].get(body['tool']) if report['accel'].get(body['tool']) == 'tensorrt' else None
                estimate = estimate_seconds(body['tool'], parsed, info, speedup=boost if isinstance(boost, (int, float)) else None)
            except Exception:
                estimate = None
                plan = None
            problem = refusal(body['tool'], parsed, stored)  # what POST /api/jobs would say: never show an estimate for a refused job
            if problem:
                return _err('refused', problem)
        return {'ok': True, 'estimateS': estimate, 'plan': plan, 'settings': parsed.model_dump()}

    def refusal(tool, parsed, stored) -> str | None:
        validate = getattr(app.state, 'validate_job', None)
        if not validate:
            return None
        probe_job = Job.new(tool, parsed, stored.name, stored.path)
        probe_job.input = stored.path
        try:
            return validate(probe_job) or None
        except Exception:
            return 'This file could not be read.'

    @app.get('/api/jobs')
    def list_jobs():
        return [j.to_dict() for j in queue.list()]

    @app.post('/api/jobs')
    def create_job(body=Body(None)):
        if not isinstance(body, dict) or not isinstance(body.get('tool'), str) or not isinstance(body.get('settings', {}), dict):
            return _bad('That job could not be read.')
        stored = store.file(body.get('fileId'))
        if stored is None:
            return _err('no_such_file', 'That file is not on this GPU any more. Add it again.', 404)
        try:
            parsed = parse_settings(body['tool'], body.get('settings') or {})
        except ValueError as e:
            return _err('bad_settings', str(e))
        try:
            store._need_space(stored.path.stat().st_size)  # room for the work files and the result
        except uploads.UploadError as e:
            return _err(e.code, e.message, e.status)
        except OSError:
            return _err('no_such_file', 'That file is not on this GPU any more. Add it again.', 404)
        job = Job.new(body['tool'], parsed, stored.name, Path('.'))
        job.file_id = stored.id
        job.steps_expected = expected_steps(body['tool'], parsed, stored.kind == 'image')
        folder = work_dir / 'jobs' / job.id
        folder.mkdir(parents=True)
        dest = folder / stored.path.name
        try:
            os.link(stored.path, dest)  # the same bytes: a 3 GB video is not copied for each tool
        except OSError:
            shutil.copy2(stored.path, dest)
        job.input = dest
        validate = getattr(app.state, 'validate_job', None)
        if validate:
            try:
                problem = validate(job)
            except Exception:
                problem = 'This file could not be read.'
            if problem:
                shutil.rmtree(folder, ignore_errors=True)
                return _err('refused', problem)
        return queue.submit(job).to_dict()

    @app.delete('/api/jobs/{job_id}')
    def cancel_or_remove(job_id: str, removeInput: str = ''):
        """Cancels a queued or running job (its folder is deleted as soon as the cancel is complete) or forgets a finished one.
        ?removeInput=1 also deletes the uploaded file the job was made from."""
        job = queue.get(job_id)
        if job is None:
            return _err('not_found', 'No such job.', 404)
        drop = removeInput.lower() in ('1', 'true', 'yes')
        if job.state in ('queued', 'running'):
            queue.cancel(job_id, remove_input=drop)
        else:
            queue.remove(job_id)  # forgets it and deletes its input, output and tickets (queue.on_remove)
            if drop and job.file_id:
                try:
                    store.delete_file(job.file_id, lambda fid: any(j.file_id == fid and j.state in ('queued', 'running') for j in queue.list()))
                except uploads.UploadError:
                    pass
        return Response(status_code=204)

    @app.get('/api/jobs/{job_id}/events')
    def job_events(job_id: str):
        if queue.get(job_id) is None:
            return _err('not_found', 'No such job.', 404)
        def stream():
            for event in queue.subscribe(job_id):
                yield f'data: {json.dumps(event)}\n\n'
        return StreamingResponse(stream(), media_type='text/event-stream', headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})

    # --- downloads -------------------------------------------------------------------------------------------------
    @app.post('/api/jobs/{job_id}/ticket')
    def make_ticket(job_id: str):
        job = queue.get(job_id)
        if job is None:
            return _err('not_found', 'No such job.', 404)
        if job.state != 'done' or job.output is None or not job.output.exists():
            return _err('not_ready', 'That file is not ready.', 409)
        return {'path': f'/api/file/{tickets.issue(job_id)}'}

    @app.get('/api/file/{ticket}')
    def ticketed_file(ticket: str):
        """Starlette's FileResponse answers Range requests (206, Content-Range) and always sends Accept-Ranges and Content-Length;
        the ticket stays valid for its whole 120 s so a browser can resume or retry."""
        job_id = tickets.redeem(ticket)
        job = queue.get(job_id) if job_id else None
        if job is None or job.state != 'done' or job.output is None or not job.output.exists():
            return _err('invalid_ticket', 'This download link has expired. Ask for a new one.', 404)
        return FileResponse(job.output, filename=job.out_name, content_disposition_type='attachment',
                            headers={'Cache-Control': 'no-store'})

    return app
