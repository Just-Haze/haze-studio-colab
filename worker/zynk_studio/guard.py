"""Innermost middleware: caps JSON request bodies and turns any unhandled error into the JSON error shape. It sits inside
the CORS middleware, so even a 500 carries the headers the page needs to read it."""
import logging
import re

from starlette.responses import JSONResponse

log = logging.getLogger('zynk_studio')
MAX_JSON_BODY = 1024 * 1024
# Chunk uploads stream their own bytes and are capped per chunk by the route itself.
_CHUNK_PATH = re.compile(r'^/api/uploads/[^/]+/[^/]+$')


class BodyTooLarge(Exception):
    pass


class Guard:
    def __init__(self, app, max_json: int = MAX_JSON_BODY):
        self.app, self.max_json = app, max_json

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        started = False
        exceeded = False

        async def tracked_send(message):
            nonlocal started
            if exceeded:  # the framework may turn the cut-off body into its own 400: whatever it says, the answer is 413
                if not started:
                    started = True
                    await JSONResponse(_TOO_BIG, status_code=413)(scope, receive, send)
                return
            if message['type'] == 'http.response.start':
                started = True
            await send(message)

        capped = not (scope['method'] == 'PUT' and _CHUNK_PATH.match(scope['path']))
        if capped:
            declared = next((v for k, v in scope['headers'] if k == b'content-length'), b'')
            if declared.isdigit() and int(declared) > self.max_json:
                await JSONResponse(_TOO_BIG, status_code=413)(scope, receive, send)
                return
            seen = 0

            def nonlocal_flag():
                nonlocal exceeded
                exceeded = True

            async def counted_receive():
                nonlocal seen
                message = await receive()
                if message['type'] == 'http.request':
                    seen += len(message.get('body', b''))
                    if seen > self.max_json:
                        nonlocal_flag()
                        raise BodyTooLarge
                return message
        else:
            counted_receive = receive
        try:
            await self.app(scope, counted_receive, tracked_send)
        except BodyTooLarge:
            if not started:
                await JSONResponse(_TOO_BIG, status_code=413)(scope, receive, send)
        except Exception:
            log.exception('unhandled error on %s %s', scope['method'], scope['path'])
            if not started:
                await JSONResponse({'error': 'server_error', 'message': 'Something went wrong on the GPU. Try again.'},
                                   status_code=500)(scope, receive, send)


_TOO_BIG = {'error': 'too_large', 'message': 'That request is too big.'}
