"""Haze Upscaler bootstrap. The notebook downloads this file and runs it only if its SHA-256 matches the one written in
the notebook. It installs the current worker bundle (pinned by latest.json), starts it on localhost with a fresh random
token, opens a Cloudflare quick tunnel and shows one button, Connect to Haze. The button's link carries the tunnel
name and the token after a '#', which the browser never sends to any server."""
import hashlib
import html
import http.client
import json
import os
import random
import re
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RAW_BASE = 'https://raw.githubusercontent.com/Just-Haze/haze-studio-colab/main/'
LATEST_URL = RAW_BASE + 'dist/latest.json'
DEFAULT_SITE = 'https://tikhaze.com'
# Where the Connect button may point. The notebook has no field for it; a developer can set HAZE_SITE, and only these are accepted.
ALLOWED_SITES = ('https://tikhaze.com', 'https://hazemethod.xyz')
ROOT = Path('/content/haze-upscaler')
WORK = Path('/content/haze-work')
PORT = 8000
CLOUDFLARED_VERSION = '2026.11.2'
CLOUDFLARED_URL = f'https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-linux-amd64'
CLOUDFLARED_SHA256 = '56f13335143ec0e22772963290683a84a04114a35ec64cbc794a4d39ff9bb8cf'
NO_GPU = ('No GPU on this session. In Colab pick Runtime → Change runtime type → T4 GPU, '
          'then press play on this cell again.')
KEEP_OPEN = 'Keep this Colab tab open while you work. Closing it stops your GPU.'
BIN_PATH = Path('/content/cloudflared')
LOG_DIR = Path('/content')  # cloudflared-1.log, cloudflared-2.log, ...: one log per attempt
PID_FILE = Path('/content/haze-pids.json')  # the two children's ids, so a re-run can end what an earlier run left behind
SETUP_LOG = Path('/content/haze-setup.log')  # what an unexpected failure was, with the token and link blanked
PROC_ROOT = Path('/proc')
# Time limits, in seconds. Step 4 (the private link) always ends in a link or an error card within TUNNEL_TOTAL_S, or within
# BUSY_TOTAL_S once the quick-tunnel service has answered 429 (too many requests), plus up to about 10 s to end the processes.
TUNNEL_TOTAL_S = 120
BUSY_TOTAL_S = 180
BUSY_PAUSES = (5, 8, 12, 15, 20)  # growing pauses (plus up to 2 s of jitter) while the service says no before giving an address
BUSY_NOTE = 'The link service is busy, trying again'
# A brand new name must not be looked up through a resolver before it exists: the resolver would remember "no such name" for
# the zone's negative TTL (60 s). So once the connection registers, trycloudflare.com's own name servers are asked directly
# (they cache nothing), and only when they say the name exists is the system resolver used. Never a public recursive resolver:
# it would remember the "no" for other people too.
AUTH_NS = ('kevin.ns.cloudflare.com', 'marjory.ns.cloudflare.com')
AUTH_PORT = 53
AUTH_TIMEOUT_S = 2
DNS_WINDOW_S = 25  # how long the name may take to appear on the name servers before the try counts as failed
BLIND_WAIT_S = 8  # when the name servers cannot be asked at all (UDP 53 blocked): wait this long, then look the name up as before
BINARY_S = 35  # the tunnel program's download, inside TUNNEL_TOTAL_S
ATTEMPT_S = 25  # one try: waiting for the address and for a registered connection
CHECK_S = 15  # one try: checking the link end to end
PROTOCOLS = (None, 'http2', 'http2')  # the default (QUIC) first, then the TCP one, which works where UDP is blocked
RECONNECTS_MAX = 5  # quick drops in a row; a link that stayed up for RECONNECT_RESET_S starts the count again
RECONNECT_RESET_S = 600
REOPEN_EVERY_S = 60  # while the link service cannot be reached, the worker stays and this is how often it is asked again
SUBDOMAIN = r'[a-z0-9-]+'
VERSION_RE = re.compile(r'^\d+\.\d+\.\d+$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')


class BootError(Exception):
    """A failure with a plain message. `kind` picks which card the person sees (see Card.fail)."""

    def __init__(self, message: str, kind: str = 'error'):
        super().__init__(message)
        self.kind = kind


_ui: dict = {'card': None, 'screen': None, 'last': 0.0}  # lets slow steps repaint the card (its seconds) once a second


def _bind(card, screen) -> None:
    _ui.update(card=card, screen=screen, last=0.0)


def _tick(force: bool = False) -> None:
    """Repaints the card at most once a second, from the main thread only. Never raises."""
    card, screen, now = _ui['card'], _ui['screen'], time.monotonic()
    if card is None or screen is None or threading.current_thread() is not threading.main_thread() or (not force and now - _ui['last'] < 1):
        return
    _ui['last'] = now
    try:
        screen.update(card)
    except Exception:
        pass


def _note(text: str | None) -> None:
    """The short line next to the active step ("Trying again (2 of 3)")."""
    if _ui['card'] is not None:
        _ui['card'].note = text
    _tick(True)


def _wait(seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(max(0.0, min(1.0, end - time.monotonic())))
        _tick()


NET_ERRORS = (OSError, http.client.HTTPException)  # URLError, HTTPError, timeouts, resets, IncompleteRead


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None  # a 3xx becomes an HTTPError instead of a second request


_NO_REDIRECT = urllib.request.build_opener(_NoRedirect)


def _get(url: str, headers: dict | None = None, total: float = 90) -> bytes:
    """One download with a real deadline: each read waits at most 20 s, the whole thing at most `total`, and a body that ends
    early is an error (a half-downloaded file never looks finished). A request that carries the token (an Authorization
    header) never follows a redirect, so the token can only ever reach the address it was meant for; downloads without it do
    (GitHub redirects)."""
    end = time.monotonic() + total
    req = urllib.request.Request(url, headers={'User-Agent': 'haze-studio-colab', **(headers or {})})
    open_ = _NO_REDIRECT.open if any(k.lower() == 'authorization' for k in (headers or {})) else urllib.request.urlopen
    with open_(req, timeout=max(1, min(20, total))) as r:
        want, parts, got = r.headers.get('Content-Length'), [], 0
        while True:
            chunk = r.read(1 << 18)
            if not chunk:
                break
            parts.append(chunk)
            got += len(chunk)
            _tick()
            if time.monotonic() > end:
                raise TimeoutError('download took too long')
        if want and want.isdigit() and got != int(want):
            raise http.client.IncompleteRead(b'', int(want) - got)
        return b''.join(parts)


def fetch(url: str, headers: dict | None = None, seconds: float = 75, tries: int = 3) -> bytes:
    """_get with retries and backoff inside one overall deadline. A failure is a plain BootError, never a raw network error."""
    end = time.monotonic() + seconds
    for i in range(tries):
        left = end - time.monotonic()
        if left < 2:
            break
        try:
            return _get(url, headers, total=left)
        except NET_ERRORS:
            if i < tries - 1:
                time.sleep(min(1 << i, max(0.0, end - time.monotonic())))
    raise BootError('The download did not finish. Check your connection and run the cell again.', 'network')


def _within(seconds: float, fn, *args, **kw):
    """Runs fn in a helper thread and gives up after `seconds` (a name lookup can block longer than any socket timeout)."""
    box: dict = {}

    def run():
        try:
            box['v'] = fn(*args, **kw)
        except BaseException as e:  # handed back to the caller below
            box['e'] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError('no answer in time')
    if 'e' in box:
        raise box['e']
    return box.get('v')


def scrub(text, *secrets_: str) -> str:
    """Blanks the token, the link and any '#c=' fragment out of a message before it is shown or written anywhere."""
    text = str(text)
    for secret in secrets_:
        if secret:
            text = text.replace(secret, '[hidden]')
    return re.sub(r'#c=\S+', '#c=[hidden]', text)


def clean_site(site: str) -> str:
    """The page the button opens. Only Haze's own addresses (and localhost, for testing) are allowed."""
    site = (site or DEFAULT_SITE).strip().rstrip('/')
    if site in ALLOWED_SITES or re.fullmatch(r'http://(localhost|127\.0\.0\.1)(:\d{1,5})?', site):
        return site
    raise BootError('HAZE_SITE is not an allowed address. Remove it, or set it to https://tikhaze.com, and run the cell again.', 'site')


def has_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return shutil.which('nvidia-smi') is not None


def gpu_info() -> tuple[str, int]:
    """The GPU's name and memory in GB, for the checklist."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        name, mb = [x.strip() for x in out.split(',')]
        return name, round(int(mb) / 1024)
    except Exception:
        return 'GPU', 0


def install(latest_url: str, root: Path, expected_sha256: str, expected_version: str) -> Path:
    """Installs the worker bundle. The notebook carries the bundle's SHA-256 and version, so latest.json (which lives in a
    repo anyone with write access could change) can only say where to download it, never which bundle to trust."""
    if not SHA_RE.fullmatch(expected_sha256 or '') or not VERSION_RE.fullmatch(expected_version or ''):
        raise BootError('This notebook is out of date. Open the latest one from tikhaze.com/upscaler.', 'outdated')
    try:
        meta = json.loads(fetch(latest_url, seconds=30))
        version, url, sha = meta['version'], meta['url'], meta['sha256']
    except (ValueError, KeyError, TypeError):
        raise BootError('The Haze Upscaler download could not be read. Run the cell again.', 'damaged') from None
    if not (isinstance(version, str) and VERSION_RE.fullmatch(version) and isinstance(url, str) and url.startswith(RAW_BASE)
            and isinstance(sha, str) and SHA_RE.fullmatch(sha)):
        raise BootError('The Haze Upscaler download looks wrong. Run the cell again.', 'damaged')
    if version != expected_version or sha != expected_sha256:
        raise BootError('The Haze Upscaler download is not the one this notebook expects. Get the latest notebook from tikhaze.com/upscaler.', 'outdated')
    app = Path(root) / version
    if (app / 'haze_studio' / 'server.py').exists():
        return app
    data = fetch(url)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise BootError('The Haze Upscaler download was damaged. Run the cell again.', 'damaged')
    staging = Path(root) / f'.{version}.part'
    zip_path = staging.with_suffix('.zip')
    try:
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        zip_path.write_bytes(data)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(staging)  # zipfile drops absolute paths and '..' parts
        zip_path.unlink()
        staging.rename(app)
    except (zipfile.BadZipFile, OSError):
        shutil.rmtree(staging, ignore_errors=True)
        zip_path.unlink(missing_ok=True)
        raise BootError('The Haze Upscaler download could not be unpacked. Run the cell again.', 'damaged') from None
    return app


PROCS: dict = {'worker': None, 'tunnel': None}  # the two child processes, so Stop can end both
POLL_S = 5


def _save_pids() -> None:
    try:
        PID_FILE.write_text(json.dumps({k: p.pid for k, p in PROCS.items() if isinstance(getattr(p, 'pid', None), int)}))
    except OSError:
        pass


def _argv(pid: int) -> list[str]:
    try:
        return [a.decode(errors='replace') for a in (PROC_ROOT / str(pid) / 'cmdline').read_bytes().split(b'\0') if a]
    except OSError:
        return []


def _ours(role: str, pid: int) -> bool:
    """True only when that process id is, right now, the worker or the tunnel program this bootstrap starts."""
    argv = _argv(pid)
    if role == 'worker':
        return 'haze_studio.main' in argv and '--work' in argv
    return bool(argv) and argv[0] == str(BIN_PATH) and 'tunnel' in argv and '--url' in argv


def _send(pid: int, sig) -> None:
    os.kill(pid, sig)


def reap_stale() -> None:
    """Running the cell again starts this file fresh, so an earlier run's worker (still holding the port, with an old token)
    or tunnel can be left over (an error that escaped, a restarted kernel). The earlier run wrote their ids to PID_FILE; only
    an id whose command line still matches ours is ended. Anything else on the port is never touched. Never raises."""
    try:
        saved = json.loads(PID_FILE.read_text())
        PID_FILE.unlink()
        for role in ('tunnel', 'worker'):
            pid = saved.get(role) if isinstance(saved, dict) else None
            if not (isinstance(pid, int) and not isinstance(pid, bool) and pid > 1 and pid != os.getpid() and _ours(role, pid)):
                continue
            for sig, grace in ((signal.SIGTERM, 5), (getattr(signal, 'SIGKILL', signal.SIGTERM), 3)):
                try:
                    _send(pid, sig)
                except OSError:
                    break
                end = time.monotonic() + grace
                while _ours(role, pid) and time.monotonic() < end:
                    time.sleep(0.25)
                if not _ours(role, pid):
                    break
    except (OSError, ValueError, AttributeError):
        pass


def _run(cmd: list[str], seconds: float) -> int:
    """subprocess.run with a deadline that keeps the card's seconds moving."""
    p = subprocess.Popen(cmd)
    end = time.monotonic() + seconds
    while True:
        try:
            return p.wait(timeout=1)
        except subprocess.TimeoutExpired:
            if time.monotonic() > end:
                p.kill()
                raise
            _tick()


def install_requirements(app: Path) -> None:
    """The worker's pinned requirements (the same ones for the worker and for the developer bench). At most 15 minutes."""
    try:
        if _run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(app / 'requirements.txt')], 900) != 0:
            raise subprocess.CalledProcessError(1, 'pip')
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        raise BootError('Could not install the parts Haze Upscaler needs. Run the cell again.', 'start') from None


def start(app: Path, token: str, port: int = PORT) -> subprocess.Popen:
    install_requirements(app)
    # The token goes in the environment, not the command line, so it is not listed by `ps`.
    env = {**os.environ, 'HAZE_STUDIO_TOKEN': token}
    try:
        log = (app / 'server.log').open('ab')
        PROCS['worker'] = subprocess.Popen([sys.executable, '-m', 'haze_studio.main', '--port', str(port), '--work', str(WORK)],
                                           cwd=str(app), stdout=log, stderr=log, env=env)
    except OSError:
        raise BootError('Haze Upscaler could not start. Run the cell again.', 'start') from None
    _save_pids()
    return PROCS['worker']


def wait_up(token: str, port: int = PORT, seconds: int = 90) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        proc = PROCS.get('worker')
        if getattr(proc, 'poll', None) and proc.poll() is not None:
            raise BootError('Haze Upscaler stopped while starting. Run the cell again.', 'start')
        try:
            _get(f'http://127.0.0.1:{port}/api/status', {'Authorization': f'Bearer {token}'}, total=5)
            return
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):  # something else holds the port with a different token
                raise BootError('An earlier Haze Upscaler is still using this session.', 'port') from None
        except NET_ERRORS:
            pass
        time.sleep(0.5)
        _tick()
    raise BootError('Haze Upscaler did not start. Run the cell again.', 'start')


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ensure_binary(path: Path | None = None, seconds: float = BINARY_S) -> Path:
    """The pinned cloudflared. A cached copy is trusted only if its hash is right; a download is retried with backoff inside
    one deadline, hash-checked, and moved into place in one step, so an interrupted run can never leave a half file behind."""
    path = Path(path or BIN_PATH)
    try:
        if path.exists() and _sha_file(path) == CLOUDFLARED_SHA256:
            return path
    except OSError:
        pass
    end, bad = time.monotonic() + seconds, False
    for i in range(3):
        left = end - time.monotonic()
        if left < 2:
            break
        try:
            data = _get(CLOUDFLARED_URL, None, total=left)
            bad = hashlib.sha256(data).hexdigest() != CLOUDFLARED_SHA256
            if not bad:
                part = path.with_name(path.name + '.part')
                part.write_bytes(data)
                part.chmod(0o755)
                os.replace(part, path)
                return path
        except NET_ERRORS:
            pass
        time.sleep(min(1 << i, max(0.0, end - time.monotonic())))
    if bad:
        raise BootError('The tunnel download was damaged. Run the cell again.', 'damaged')
    raise BootError('The tunnel download did not finish. Check your connection and run the cell again.', 'network')


def _end(proc) -> None:
    """Ends one child. Never raises."""
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass
    except Exception:
        pass


REGISTERED = re.compile(r'registered\s+tunnel\s+connection|connection\s+\S+\s+registered', re.I)  # "Registered tunnel connection connIndex=0 ..."
RATE_LIMITED = re.compile(r'\b429\b|too\s+many\s+requests|rate.?limit|error\s+code:?\s*1015', re.I)


class _Retry(Exception):
    """One tunnel launch failed. kind 'try': it got far enough to count as a connection try (an address but no connection, a
    failed check, a program that cannot start). 'busy': the service said 429. 'early': it ended before any address."""

    def __init__(self, kind: str = 'try'):
        super().__init__()
        self.kind = kind


def _is_dns(e: urllib.error.URLError) -> bool:
    r = e.reason
    return isinstance(r, socket.gaierror) or any(w in str(r).lower() for w in ('name or service', 'name resolution', 'getaddrinfo'))


def _check(url: str, token: str, proc, until: float) -> bool:
    """/api/status through the public address with the token. True when it answers, or when the only thing wrong is that the
    brand new name has not reached this machine's DNS yet, every time (its connection is registered, and the person's own
    browser looks the name up on its own); False for anything else (an edge error such as 404 or 530 is retried until the
    window ends and then fails), or when the tunnel program ends."""
    only_lag = True
    while True:
        try:
            _within(max(2.0, min(10.0, until - time.monotonic())), _get, url + '/api/status', {'Authorization': f'Bearer {token}'}, total=8)
            return True
        except urllib.error.HTTPError as e:
            only_lag = False  # 404 / 530 (the edge does not know the name yet) are asked again until the window ends, never trusted
        except urllib.error.URLError as e:
            only_lag = only_lag and _is_dns(e)
        except (TimeoutError, *NET_ERRORS):
            only_lag = False
        if proc.poll() is not None:
            return False
        if time.monotonic() + 2 >= until:
            return only_lag
        time.sleep(1.5)
        _tick()


def _auth_servers() -> list[tuple[str, int]]:
    """(address, port) of trycloudflare.com's name servers, found with the ordinary resolver (their own names are old, so
    that is safe). Empty when they cannot be resolved."""
    found = []
    for name in AUTH_NS:
        try:
            infos = _within(3, socket.getaddrinfo, name, AUTH_PORT, socket.AF_INET, socket.SOCK_DGRAM)
        except (OSError, TimeoutError):
            continue
        found += [(i[4][0], AUTH_PORT) for i in infos[:1]]
    return found


def _dns_answer(data: bytes, qid: int, question: bytes) -> str | None:
    """'found' (an A record), 'missing' (NXDOMAIN, or no A record), or None for anything that is not a proper answer to OUR
    question: wrong id, wrong question, not a reply, a server error, a short or garbled packet."""
    try:
        rid, flags, qd, an = struct.unpack('>HHHH', data[:8])
        if rid != qid or not flags & 0x8000 or qd != 1 or data[12:12 + len(question)].lower() != question:
            return None
        if flags & 15 == 3:
            return 'missing'
        if flags & 15 != 0:
            return None
        pos = 12 + len(question)
        for _ in range(an):
            while True:  # the record's name: labels or a pointer
                n = data[pos]
                if n & 0xC0 == 0xC0:
                    pos += 2
                    break
                pos += 1 + n
                if n == 0:
                    break
            kind, klass, _ttl, size = struct.unpack('>HHIH', data[pos:pos + 10])
            pos += 10 + size
            if pos > len(data):
                return None
            if kind == 1 and klass == 1 and size == 4:
                return 'found'
        return 'missing'
    except (struct.error, IndexError):
        return None


def _ask(server: tuple[str, int], host: str) -> str | None:
    """One plain UDP query (A record, no recursion, random id) to one name server. Only the host name is sent."""
    qid = secrets.randbits(16)
    question = b''.join(bytes([len(p)]) + p.encode() for p in host.lower().split('.')) + b'\0' + struct.pack('>HH', 1, 1)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(AUTH_TIMEOUT_S)
            s.sendto(struct.pack('>HHHHHH', qid, 0, 1, 0, 0, 0) + question, server)
            for _ in range(8):  # a stray or wrong packet is ignored and the wait goes on
                data, peer = s.recvfrom(1500)
                if peer[0] == server[0]:
                    answer = _dns_answer(data, qid, question)
                    if answer:
                        return answer
    except OSError:
        pass
    return None


def _name_ready(host: str, until: float) -> str:
    """Polls the name servers about once a second. 'found': they all that answered say the name exists. 'missing': they
    answered, but the name never appeared before `until`. 'blind': they could not be asked (nothing valid came back)."""
    servers = _auth_servers()
    seen, quiet = False, 0
    while servers:
        got = [r for r in (_ask(sv, host) for sv in servers) if r]
        if got:
            seen = True
            if all(r == 'found' for r in got):
                return 'found'
        else:
            quiet += 1
            if not seen and quiet >= 2:
                break
        if time.monotonic() + 1 >= until:
            return 'missing' if seen else 'blind'
        time.sleep(1)
        _tick()
    return 'blind'


def _attempt(binary: Path, port: int, token: str, n: int, proto: str | None, end: float) -> str:
    """One try: start the tunnel program (its own log), wait for the address AND a registered connection, check the link."""
    log = LOG_DIR / f'cloudflared-{n}.log'
    cmd = [str(binary), 'tunnel', '--no-autoupdate', *(['--protocol', proto] if proto else []), '--url', f'http://127.0.0.1:{port}']
    fh = None
    try:
        fh = log.open('wb')  # logs go to a file, never a pipe nobody reads (a full pipe stalls cloudflared)
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
    except OSError:
        if fh:
            fh.close()
        raise _Retry() from None
    PROCS['tunnel'] = proc
    _save_pids()
    give = min(end, time.monotonic() + ATTEMPT_S)
    url, registered = None, False
    try:
        while True:
            ended = proc.poll() is not None  # asked first, so the log read below holds everything it wrote
            text = log.read_text(errors='replace') if log.exists() else ''
            url, registered = url or tunnel_url(text), registered or bool(REGISTERED.search(text))
            if ended:  # it ended on its own: no waiting. Before any address that is the service saying no, not a failed connection
                raise _Retry(('busy' if RATE_LIMITED.search(text) else 'early') if not url else 'try')
            if url and registered:
                break
            if time.monotonic() >= give:
                raise _Retry()
            time.sleep(0.5)
            _tick()
        _note('Checking the link')
        asked = time.monotonic()
        name = _name_ready(url.split('//', 1)[1], min(end, asked + DNS_WINDOW_S))  # before anything uses the system resolver
        if name == 'missing':
            raise _Retry()  # the name servers answered and the name is not there: a failed try, not lag
        if name == 'blind':
            _wait(max(0.0, BLIND_WAIT_S - (time.monotonic() - asked)))
        if not _check(url, token, proc, min(end, time.monotonic() + CHECK_S)):
            raise _Retry()
        return url
    except BaseException:
        _end(proc)
        PROCS['tunnel'] = None
        fh.close()
        raise


def tunnel(port: int = PORT, token: str = '') -> str:
    """Opens a quick tunnel and returns its address once it really works. Up to three connection tries (default protocol, then
    http2), each noticing an early exit at once and ending its own process before the next. A launch the service refuses (429)
    or that ends before any address does not use up a try: it is asked again with growing pauses, and rate limiting extends the
    deadline from TUNNEL_TOTAL_S to BUSY_TOTAL_S."""
    t0 = time.monotonic()
    limit = t0 + TUNNEL_TOTAL_S
    binary = ensure_binary(seconds=min(BINARY_S, limit - t0))
    launches = tries = waits = 0
    last = 'try'
    while tries < len(PROTOCOLS) and limit - time.monotonic() >= 10:
        _note(BUSY_NOTE if last == 'busy' else f'Trying again ({tries + 1} of {len(PROTOCOLS)})' if tries else None)
        launches += 1
        try:
            return _attempt(binary, port, token, launches, PROTOCOLS[tries], limit)
        except _Retry as r:
            last = r.kind
        if last == 'busy':
            limit = t0 + BUSY_TOTAL_S
        if last == 'try':
            tries, pause = tries + 1, 2.0
        else:
            pause, waits = BUSY_PAUSES[min(waits, len(BUSY_PAUSES) - 1)] + random.uniform(0, 2), waits + 1
        pause = min(pause, limit - time.monotonic() - 10)
        if pause <= 0 and last != 'try':
            break  # no room left for another pause and a launch: the service said no until the end
        if pause > 0 and tries < len(PROTOCOLS):
            _wait(pause)
    if last == 'busy':
        raise BootError('The link service is busy. Wait a minute and run the cell again.', 'link_busy')
    raise BootError(f'The private link did not open after {len(PROTOCOLS)} tries. Run the cell again.' if tries >= len(PROTOCOLS)
                    else 'The private link did not open in time. Run the cell again.', 'link')


def tunnel_url(text: str) -> str | None:
    m = re.search(rf'https://(?!api\.)({SUBDOMAIN})\.trycloudflare\.com', text)
    return m.group(0) if m else None


def connect_link(site: str, tunnel: str, token: str) -> str:
    """{site}/upscaler#c={subdomain}~{token}: the fragment is read by the page and wiped, and is never sent to a server."""
    m = re.fullmatch(rf'https://({SUBDOMAIN})\.trycloudflare\.com', tunnel)
    if not m:
        raise BootError('The private link looked wrong. Run the cell again.', 'link')
    return f'{site}/upscaler#c={m.group(1)}~{token}'


# --- the card ------------------------------------------------------------------------------------------------------
# What the person sees under the cell: one designed card, updated in place as each stage is really reached. It is plain
# inline HTML and CSS: no script, no image, no font and no address other than Haze's own is ever loaded or called.
STEPS = ('GPU found', 'Haze Upscaler downloaded and checked', 'Models ready', 'Private link open')
WORKING = ('Looking for your GPU', 'Downloading and checking', 'Starting the worker', 'Opening your private link')
UNREACHABLE = 'The link service could not be reached. Your GPU and your files are safe. Trying again every minute.'
RELINKED = 'Your private link changed. Press Connect to Haze again.'
QUIET_LINE = 'Your files go from your browser to this session. Nothing is stored after it ends.'
# The real Haze wordmark (assets/logo.svg on the site), path data unchanged. Never redrawn.
WORDMARK = ('<svg class="hz-logo" viewBox="0 0 461 100" role="img" aria-label="Haze" focusable="false"><g fill="currentColor">'
            '<path d="M0 0H26V50L86 28V0H112V100H86V50L26 72V100H0Z"/>'
            '<path transform="translate(122 0)" d="M0 100L46 0H78L124 100H95L85.8 80H38.2L29 100ZM48.3 58H75.7L62 28.3Z"/>'
            '<path transform="translate(251 0)" d="M0 0H104V22L37 78H104V100H0V78L67 22H0Z"/>'
            '<path transform="translate(369 0)" d="M0 0H92V22H26V39H84V61H26V78H92V100H0Z"/></g></svg>')
ICON_CHECK = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M3.5 8.5l3 3 6-6.5"/></svg>'
ICON_BANG = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M8 3.5v5.5M8 11.8v.7"/></svg>'
ICON_ARROW = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M5 11l6-6M6 5h5v5"/></svg>'

# kind -> (title, what happened, what to do). The first line of "what to do" is a numbered list when it has several.
ERRORS = {
    'no_gpu': ('No GPU on this session', 'Colab is running on a plain processor, so there is nothing to speed up.',
               ['Open Runtime, then Change runtime type.', 'Pick T4 GPU and press Save.', 'Press play on this cell again.']),
    'damaged': ('The download was damaged', 'Nothing was installed. Haze Upscaler only runs files it has checked.',
                ['Run the cell again.', 'If it keeps happening, check your connection.']),
    'outdated': ('This notebook is out of date', 'A newer Haze Upscaler is out and this copy does not match it.',
                 ['Open the newest notebook from the Haze page and press play there.']),
    'link': ('The private link could not open', 'Your GPU is fine. Only the link to it did not open.',
             ['Run the cell again.']),
    'link_busy': ('The link service is busy', 'Your GPU is fine. Too many links are being opened right now.',
                  ['Wait a minute.', 'Run the cell again.']),
    'link_lost': ('The private link stopped', 'The link kept closing, so Haze Upscaler was stopped and files from this session are gone.',
                  ['Run the cell again.']),
    'worker_lost': ('Haze Upscaler stopped', 'The worker on this GPU ended, so files from this session are gone.', ['Run the cell again.']),
    'start': ('Haze Upscaler did not start', 'The worker did not answer in time.', ['Run the cell again.']),
    'network': ('The download did not finish', 'The connection dropped or was too slow. Nothing was installed.',
                ['Run the cell again.', 'If it keeps happening, check your connection.']),
    'port': ('Haze Upscaler is already running', 'An earlier run on this session is still using the worker, and it could not be ended safely.',
             ['Open Runtime, then Restart session.', 'Press play on this cell again.']),
    'site': ('That site address is not allowed', 'HAZE_SITE must be https://tikhaze.com. Nothing was started.',
             ['Remove HAZE_SITE, or set it to https://tikhaze.com.', 'Press play again.']),
}
DEFAULT_ERROR = ('Something went wrong', '', ['Run the cell again.', 'If it keeps happening, open Runtime, then Restart session.'])


def fmt_s(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 10:
        return f'{seconds:.1f} s'
    seconds = round(seconds)
    if seconds < 60:
        return f'{seconds} s'
    m, s = divmod(seconds, 60)
    return f'{m} min {s} s' if s else f'{m} min'


class Card:
    """The state behind the card: four steps (pending, active, done, failed), the GPU, the link and any error."""

    def __init__(self, site: str = DEFAULT_SITE, clock=time.monotonic):
        self.site, self.clock = site, clock
        self.state = ['pending'] * 4
        self.started: list[float | None] = [None] * 4
        self.took: list[float | None] = [None] * 4
        self.t0 = clock()
        self.t_end: float | None = None
        self.gpu: tuple[str, int] | None = None
        self.link: str | None = None
        self.error: tuple[str, str] | None = None
        self.live: dict | None = None  # what the worker says once ready: connected, job counts, GPU memory
        self.stopped = False
        self.note: str | None = None  # a short line beside the active step ("Trying again (2 of 3)")
        self.reconnecting = False  # the worker is fine and a new private link is being opened
        self.relinked = False  # the link is a new one: the person must press Connect again
        self.unreachable = False  # reconnecting, and the link service could not be reached on the last try

    def begin(self, i: int) -> None:
        self.state[i], self.started[i], self.note = 'active', self.clock(), None

    def finish(self, i: int) -> None:
        self.state[i], self.note = 'done', None
        self.took[i] = self.clock() - (self.started[i] if self.started[i] is not None else self.clock())
        if all(s == 'done' for s in self.state):
            self.t_end = self.clock()

    def fail(self, kind: str, message: str) -> None:
        self.state = ['failed' if s == 'active' else s for s in self.state]
        self.error = (kind, message)
        self.note, self.reconnecting, self.unreachable = None, False, False
        self.t_end = self.clock()

    @property
    def ready(self) -> bool:
        return self.link is not None and self.error is None and not self.stopped and all(s == 'done' for s in self.state)

    def elapsed(self) -> float:
        return (self.t_end if self.t_end is not None else self.clock()) - self.t0

    def text(self) -> list[str]:
        """The same story as plain lines, for a terminal (no notebook)."""
        lines = []
        for i, s in enumerate(self.state):
            if s == 'done':
                lines.append(f'{STEPS[i]}' + (f': {self.gpu[0]}, {self.gpu[1]} GB' if i == 0 and self.gpu and self.gpu[1] else ''))
        if self.error:
            lines.append(self.error[1])
        if self.stopped:
            lines.append('Stopped. Press play to start again.')
        if self.unreachable:
            lines.append(UNREACHABLE)
        if self.ready:
            lines += ([RELINKED] if self.relinked else []) + [f'Connect to Haze: {self.link}', KEEP_OPEN]
        return lines


CSS = '''
.hz { box-sizing: border-box; width: 100%; max-width: 640px; margin: 4px 0; padding: 12px; background: #0a0a0a; color: #f4f4f5;
  border: 1px solid rgba(255,255,255,.08); border-radius: 20px; font: 15px/1.45 -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
.hz *, .hz *::before, .hz *::after { box-sizing: border-box; }
.hz p, .hz h2, .hz ol { margin: 0; padding: 0; }
.hz-top { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding: 4px 6px 14px; }
.hz-logo { display: block; height: 18px; width: auto; color: #f6f6f8; }
.hz-tag { font-size: 12px; font-weight: 800; letter-spacing: .16em; color: #b9b9c0; }
.hz-chip { margin-left: auto; display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border: 1px solid rgba(255,255,255,.12);
  border-radius: 999px; font-size: 13px; font-weight: 700; color: #f4f4f5; white-space: nowrap; }
.hz-chip i { width: 7px; height: 7px; border-radius: 50%; background: #9dff3a; }
.hz-panel { padding: 20px; background: #121214; border: 1px solid rgba(255,255,255,.08); border-radius: 8px; }
.hz-title { font-size: 26px; line-height: 1.15; font-weight: 800; letter-spacing: -.015em; color: #f4f4f5; }
.hz-sub { margin-top: 6px; font-size: 14px; color: #b9b9c0; }
.hz-bar { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin: 16px 0 6px; }
.hz-bar span { height: 4px; border-radius: 2px; background: rgba(255,255,255,.1); }
.hz-bar span[data-state="done"] { background: #9dff3a; }
.hz-bar span[data-state="active"] { background: rgba(157,255,58,.45); animation: hz-fade 1.6s ease-in-out infinite; }
.hz-bar span[data-state="failed"] { background: #ffb547; }
.hz-steps { list-style: none; }
.hz-step { display: flex; flex-wrap: wrap; align-items: center; gap: 2px 12px; padding: 11px 0; border-bottom: 1px solid rgba(255,255,255,.06); }
.hz-step:last-child { border-bottom: 0; }
.hz-mark { position: relative; flex: none; width: 22px; height: 22px; border-radius: 50%; border: 2px solid #3b3b42; display: grid; place-items: center; }
.hz-mark svg { width: 14px; height: 14px; fill: none; stroke: #0a0a0a; stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round; }
.hz-step[data-state="done"] .hz-mark { background: #9dff3a; border-color: #9dff3a; }
.hz-step[data-state="active"] .hz-mark { border-color: #9dff3a; animation: hz-pulse 1.6s ease-out infinite; }
.hz-step[data-state="active"] .hz-mark::after { content: ""; width: 8px; height: 8px; border-radius: 50%; background: #9dff3a; }
.hz-step[data-state="failed"] .hz-mark { background: #ffb547; border-color: #ffb547; }
.hz-label { flex: 1 1 0; min-width: 0; font-weight: 700; color: #f4f4f5; }
.hz-step[data-state="pending"] .hz-label { color: #8e8e97; font-weight: 600; }
.hz-detail { flex: none; font-size: 13px; color: #b9b9c0; font-variant-numeric: tabular-nums; }
.hz-step[data-state="pending"] .hz-detail { display: none; }
.hz-live { margin-top: 14px; }
.hz-liverow { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 700; color: #f4f4f5; }
.hz-dot { flex: none; width: 8px; height: 8px; border-radius: 50%; background: #3b3b42; }
.hz-dot[data-on="1"] { background: #9dff3a; animation: hz-pulse 1.6s ease-out infinite; }
.hz-stats { margin-top: 2px; padding-left: 16px; font-size: 13px; color: #b9b9c0; font-variant-numeric: tabular-nums; }
.hz-rule { height: 1px; margin: 6px 0 18px; background: rgba(255,255,255,.08); border: 0; }
.hz-go { display: flex; align-items: center; justify-content: center; gap: 8px; width: 100%; min-height: 52px; padding: 0 24px; border-radius: 999px;
  background: #f4f4f5; color: #0a0a0a; font-size: 17px; font-weight: 800; text-decoration: none; transition: background .15s ease; }
.hz a.hz-go, .hz a.hz-go:visited, .hz a.hz-go:hover { color: #0a0a0a !important; text-decoration: none; }
.hz-go:hover { background: #ffffff; }
.hz-go:focus-visible { outline: 2px solid #9dff3a; outline-offset: 3px; }
.hz-go svg { width: 18px; height: 18px; fill: none; stroke: #0a0a0a; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.hz-keep { margin-top: 14px; font-size: 14px; font-weight: 600; color: #f4f4f5; }
.hz-quiet { margin-top: 4px; font-size: 13px; color: #8e8e97; }
.hz-todo { margin-top: 14px; padding-left: 0; list-style-position: inside; font-size: 14px; color: #f4f4f5; }
.hz-todo li { margin: 3px 0; padding-left: 2px; }
.hz-todo li::marker { color: #8e8e97; font-weight: 700; }
.hz-why { margin-top: 6px; font-size: 14px; color: #b9b9c0; }
.hz-lost { margin-top: 14px; }
@keyframes hz-pulse { 0% { box-shadow: 0 0 0 0 rgba(157,255,58,.4); } 70%, 100% { box-shadow: 0 0 0 7px rgba(157,255,58,0); } }
@keyframes hz-fade { 0%, 100% { opacity: .45; } 50% { opacity: 1; } }
@media (max-width: 440px) {
  .hz { padding: 8px; border-radius: 16px; }
  .hz-panel { padding: 16px; border-radius: 8px; }
  .hz-title { font-size: 22px; }
  .hz-chip { margin-left: 0; }
  .hz-detail { flex-basis: 100%; padding-left: 34px; }
  .hz-go { font-size: 16px; }
}
@media (prefers-reduced-motion: reduce) {
  .hz *, .hz *::before, .hz *::after { animation: none; transition: none; }
}
'''


def _e(value) -> str:
    return html.escape(str(value), quote=True)


def _step(i: int, card: Card) -> str:
    state = card.state[i]
    mark = {'done': ICON_CHECK, 'failed': ICON_BANG}.get(state, '')
    if state == 'done':
        detail = fmt_s(card.took[i] or 0)
        if i == 0 and card.gpu:
            detail = f'{_e(card.gpu[0])}{", " + str(card.gpu[1]) + " GB" if card.gpu[1] else ""} &middot; {detail}'
    elif state == 'active':
        detail = 'Reopening your private link' if i == 3 and card.reconnecting else WORKING[i]
        if card.note:
            detail += f' &middot; {_e(card.note)}'
        if card.started[i] is not None:
            detail += f' &middot; {int(max(0, card.clock() - card.started[i]))} s'
    else:
        detail = ''
    return (f'<li class="hz-step" data-state="{state}"><span class="hz-mark">{mark}</span>'
            f'<span class="hz-label">{_e(STEPS[i])}</span><span class="hz-detail">{detail}</span></li>')


def _num(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def fmt_mem(used_mb, total_mb):
    """(used GB with one decimal, total GB), or None when the GPU's memory is not known."""
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (used_mb, total_mb)) or total_mb <= 0 or used_mb < 0:
        return None
    return round(used_mb / 1024, 1), round(total_mb / 1024)


def _live(card: Card) -> str:
    """One quiet status row. The same elements on every tick, so rewriting it never moves anything."""
    live = card.live or {}
    on = live.get('connected') is True
    mem = live.get('mem')
    mem_text = ''
    if isinstance(mem, (tuple, list)) and len(mem) == 2 and all(isinstance(v, (int, float)) for v in mem):
        mem_text = f' &middot; GPU memory {_e(f"{mem[0]:g}")} of {_e(f"{mem[1]:g}")} GB'
    counts = f'{_num(live.get("running"))} running, {_num(live.get("queued"))} waiting, {_num(live.get("done"))} done'
    return (f'<div class="hz-live"><p class="hz-liverow"><i class="hz-dot"{" data-on=" + chr(34) + "1" + chr(34) if on else ""}></i>'
            f'<span>{"Connected to Haze" if on else "Waiting for Haze to connect"}</span></p>'
            f'<p class="hz-stats">{counts}{mem_text}</p></div>')


def render(card: Card) -> str:
    """The whole card as one HTML string. Everything that varies is escaped."""
    chip = ''
    if card.gpu and not card.stopped:
        name, gb = card.gpu
        chip = f'<span class="hz-chip"><i></i>{_e(name)}{", " + str(int(gb)) + " GB" if gb else ""}</span>'
    if card.stopped:
        head = '<h2 class="hz-title">Stopped</h2><p class="hz-sub">Press play to start again.</p>'
    elif card.error:
        title, why, todo = ERRORS.get(card.error[0], DEFAULT_ERROR)
        if card.error[0] not in ERRORS:
            why = card.error[1]
        head = f'<h2 class="hz-title">{_e(title)}</h2><p class="hz-sub">{_e(why)}</p>'
    elif card.reconnecting:
        sub = UNREACHABLE if card.unreachable else 'Your GPU and your files are safe. Opening a new private link.'
        head = f'<h2 class="hz-title">Reconnecting</h2><p class="hz-sub">{_e(sub)}</p>'
    elif card.ready:
        sub = RELINKED if card.relinked else f'Ready in {fmt_s(card.elapsed())}.'
        head = f'<h2 class="hz-title">Your GPU is ready</h2><p class="hz-sub">{_e(sub)}</p>'
    else:
        head = '<h2 class="hz-title">Getting your GPU ready</h2><p class="hz-sub">About a minute. Keep this tab open.</p>'
    bar = ''.join(f'<span data-state="{s}"></span>' for s in card.state)
    steps = ''.join(_step(i, card) for i in range(4))
    if card.stopped:
        tail = ''
    elif card.error:
        _, _, todo = ERRORS.get(card.error[0], DEFAULT_ERROR)
        items = ''.join(f'<li>{_e(t)}</li>' for t in todo)
        tail = f'<hr class="hz-rule"><ol class="hz-todo">{items}</ol>'
        if card.error[0] == 'outdated':
            tail += (f'<a class="hz-go hz-lost" href="{_e(card.site)}/upscaler" target="_blank" rel="noopener noreferrer">'
                     f'Open the newest notebook{ICON_ARROW}</a>')
    elif card.ready:
        tail = (f'<hr class="hz-rule"><a class="hz-go" href="{_e(card.link)}" target="_blank" rel="noopener noreferrer">'
                f'Connect to Haze{ICON_ARROW}</a>{_live(card)}<p class="hz-keep">{_e(KEEP_OPEN)}</p><p class="hz-quiet">{_e(QUIET_LINE)}</p>')
    else:
        tail = ''
    body = '' if card.stopped else f'<div class="hz-bar">{bar}</div><ol class="hz-steps">{steps}</ol>{tail}'
    return (f'<div class="hz" role="status" aria-live="polite"><style>{CSS}</style>'
            f'<div class="hz-top">{WORDMARK}<span class="hz-tag">UPSCALER</span>{chip}</div>'
            f'<div class="hz-panel">{head}{body}</div></div>')


def in_notebook() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


class Screen:
    """Shows the card once, then rewrites that same output as the card changes (a display handle)."""

    def __init__(self):
        self.handle = None
        self._seen: set[str] = set()

    def update(self, card: Card) -> None:
        if not in_notebook():
            for line in card.text():
                if line not in self._seen:
                    self._seen.add(line)
                    print(line)
            return
        from IPython.display import HTML, display
        if self.handle is None:
            self.handle = display(HTML(render(card)), display_id=True)
        else:
            self.handle.update(HTML(render(card)))


def local_status(token: str, port: int = PORT) -> dict | None:
    """The worker's own status, read on this machine (127.0.0.1), never through the tunnel. None when it cannot be read."""
    try:
        data = json.loads(_get(f'http://127.0.0.1:{port}/api/status', {'Authorization': f'Bearer {token}'}))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get('jobs'), dict) else None


def _live_from(status: dict) -> dict:
    gpu = status.get('gpu') if isinstance(status.get('gpu'), dict) else {}
    jobs = status['jobs']
    return {'connected': status.get('connected') is True, 'running': _num(jobs.get('running')), 'queued': _num(jobs.get('queued')),
            'done': _num(jobs.get('done')), 'mem': fmt_mem(gpu.get('memUsedMb'), gpu.get('memTotalMb'))}


def stop_all() -> None:
    """Ends the worker and the tunnel. Never raises: it runs when the person presses Stop."""
    for key in ('tunnel', 'worker'):
        proc = PROCS.get(key)
        if proc is not None:
            _end(proc)
    try:
        PID_FILE.unlink()
    except OSError:
        pass


def reopen(card: Card, screen, token: str, port: int) -> bool:
    """The tunnel died but the worker did not. A quick tunnel cannot come back under its old name, so open a new one (the
    same bounded tries); the worker, its token and the person's files stay. False when no new link could be opened."""
    PROCS['tunnel'] = None
    again = card.reconnecting  # already waiting for the link service: keep the seconds running
    card.reconnecting, card.link, card.live, card.t_end, card.unreachable = True, None, None, None, False
    if again:
        card.note = None
    else:
        card.begin(3)
    screen.update(card)
    try:
        link = connect_link(card.site, tunnel(port, token), token)
    except Exception:
        return False
    card.link, card.reconnecting, card.relinked, card.unreachable = link, False, True, False
    card.finish(3)
    screen.update(card)
    return True


def watch(card: Card, screen, token: str, port: int = PORT) -> None:
    """Keeps the cell alive after Ready: every few seconds it rewrites the same card with what the worker says. If the tunnel
    dies it opens a new one and asks the person to press Connect again. If no new link can be opened the worker stays (and so
    do the person's files) and the link service is asked again every REOPEN_EVERY_S until it answers or the person stops the
    cell. Only a worker that died, or a link that keeps dropping quickly (more than RECONNECTS_MAX times, each within
    RECONNECT_RESET_S of the last), ends the run on an error card. An interrupt stops both and shows Stopped."""
    _bind(card, screen)
    lost, up_since, next_try = 0, time.monotonic(), 0.0
    try:
        while True:
            now = time.monotonic()
            worker, link = PROCS.get('worker'), PROCS.get('tunnel')
            if worker is not None and worker.poll() is not None:
                card.state[2] = 'failed'  # the worker is the step that stopped
                card.link = None
                card.fail('worker_lost', ERRORS['worker_lost'][1])
                stop_all()
                screen.update(card)
                return
            dead = link is not None and link.poll() is not None
            if dead and not card.reconnecting:
                lost = 1 if now - up_since >= RECONNECT_RESET_S else lost + 1  # a link that held for a while starts the count again
                if lost > RECONNECTS_MAX:
                    card.state[3] = 'failed'
                    card.link = None
                    card.fail('link_lost', ERRORS['link_lost'][1])
                    stop_all()
                    screen.update(card)
                    return
            if dead or card.reconnecting:
                if now >= next_try:
                    if reopen(card, screen, token, port):
                        up_since, next_try = time.monotonic(), 0.0
                        continue
                    card.unreachable, card.note = True, 'Trying again in about a minute'
                    next_try = time.monotonic() + REOPEN_EVERY_S
                screen.update(card)
                time.sleep(POLL_S)
                continue
            status = local_status(token, port)
            if status is not None:
                card.live = _live_from(status)
            elif card.live is None:
                card.live = {'connected': False, 'running': 0, 'queued': 0, 'done': 0, 'mem': None}
            screen.update(card)
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        _stopped(card, screen)


def _stopped(card: Card, screen) -> None:
    stop_all()
    card.stopped, card.link, card.live = True, None, None
    screen.update(card)


def run_bench(app: Path) -> int:
    """HAZE_DEV_BENCH=1: runs haze_studio.bench from the checked bundle and prints what it says as it says it."""
    env = {k: v for k, v in os.environ.items() if k != 'HAZE_STUDIO_TOKEN'}
    p = subprocess.Popen([sys.executable, '-u', '-m', 'haze_studio.bench'], cwd=str(app), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='', flush=True)
    return p.wait()


STEP_FAILED = ('Your GPU could not be checked.', 'The download could not finish.', 'Haze Upscaler could not start.',
               'The private link could not open.')


def _give_up(card: Card, screen, kind: str, message: str, token: str | None, error: BaseException | None = None) -> None:
    """Ends the run on a failed card: both children stopped, and nothing secret in anything shown or written."""
    link = card.link
    card.link = None
    if error is not None:
        try:
            with SETUP_LOG.open('a', encoding='utf-8') as f:
                f.write(scrub(f'{type(error).__name__}: {error}', token or '', link or '') + '\n')
        except Exception:
            pass
    card.fail(kind, scrub(message, token or '', link or ''))
    stop_all()
    try:
        screen.update(card)
    except Exception:
        pass


def main(site: str | None = None, bundle_sha256: str = '', bundle_version: str = '', latest_url: str = LATEST_URL,
         screen=None, clock=time.monotonic) -> None:
    screen = screen or Screen()
    site = site or os.environ.get('HAZE_SITE') or DEFAULT_SITE  # test-only override; the notebook form has no field for it
    card = Card(site if site in ALLOWED_SITES else DEFAULT_SITE, clock)
    _bind(card, screen)
    token = None
    try:
        card.site = clean_site(site)
    except BootError as e:
        card.fail(e.kind, str(e))
        screen.update(card)
        return
    try:
        card.begin(0)
        screen.update(card)
        if not has_gpu():
            card.fail('no_gpu', NO_GPU)  # no download, no server, no tunnel: nothing starts on a CPU session
            screen.update(card)
            return
        card.gpu = gpu_info()
        card.finish(0)
        card.begin(1)
        screen.update(card)
        reap_stale()
        app = install(latest_url, ROOT, bundle_sha256, bundle_version)
        card.finish(1)
        if os.environ.get('HAZE_DEV_BENCH') == '1':  # developer entry: the T4 proof replaces the worker (the same checked bundle)
            screen.update(card)
            install_requirements(app)
            run_bench(app)
            return
        card.begin(2)
        screen.update(card)
        token = secrets.token_urlsafe(32)
        start(app, token)
        wait_up(token)
        card.finish(2)
        card.begin(3)
        screen.update(card)
        card.link = connect_link(card.site, tunnel(PORT, token), token)
        card.finish(3)
        screen.update(card)
        watch(card, screen, token)
    except BootError as e:
        _give_up(card, screen, e.kind, str(e), token)
    except KeyboardInterrupt:
        _stopped(card, screen)
    except Exception as e:  # anything unexpected still ends on a card, with both children stopped
        step = next((i for i, st in enumerate(card.state) if st == 'active'), 3)
        _give_up(card, screen, 'unexpected', f'{STEP_FAILED[step]} Nothing is left running.', token, e)
