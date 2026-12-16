"""Bearer-token check and the CORS allow-list. The token is made by the notebook and lives only in the page's memory."""
import hmac
import re

from starlette.responses import JSONResponse

# Exact scheme + host. Dev servers may be on any port; nothing else may call the worker from a browser.
ALLOWED_ORIGINS = ['https://zynk4k.vercel.app']
ALLOWED_ORIGIN_REGEX = r'^http://(localhost|127\.0\.0\.1)(:\d{1,5})?$'
MIN_TOKEN_LENGTH = 20
UNAUTHORIZED = {'error': 'unauthorized', 'message': 'This link is not allowed. Open the notebook again.'}
_TICKET_PATH = re.compile(r'^/api/file/[0-9a-f]{64}$')


def check(header: str | None, token: str) -> bool:
    """True when `header` is exactly `Bearer <token>`. The comparison takes the same time wherever it differs."""
    if not token or not isinstance(header, str):
        return False
    scheme, sep, value = header.partition(' ')
    if not sep or scheme.lower() != 'bearer':
        return False
    return hmac.compare_digest(value.encode('utf-8', 'surrogatepass'), token.encode('utf-8'))


class RequireToken:
    """ASGI middleware: 401 with no detail unless the bearer token is right. OPTIONS (CORS preflight) and the one-time
    file route are exempt; a ticket is its own credential."""

    def __init__(self, app, token: str, on_auth=None):
        self.app, self.token, self.on_auth = app, token, on_auth

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'lifespan':
            await self.app(scope, receive, send)
            return
        if scope['type'] != 'http':  # websockets and anything else are never served: refuse the handshake
            if scope['type'] == 'websocket':
                await receive()
                await send({'type': 'websocket.close', 'code': 1008})
            return
        if scope['method'] != 'OPTIONS' and not (
                scope['method'] == 'GET' and _TICKET_PATH.match(scope['path'])):
            header = next((v.decode('latin-1') for k, v in scope['headers'] if k == b'authorization'), None)
            if not check(header, self.token):
                await JSONResponse(UNAUTHORIZED, status_code=401)(scope, receive, send)
                return
            if self.on_auth is not None and any(k == b'origin' for k, _ in scope['headers']):
                self.on_auth()  # a browser made an authenticated call (the notebook's own local calls send no Origin)
        await self.app(scope, receive, send)
