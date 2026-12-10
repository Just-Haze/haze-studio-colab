"""Haze Upscaler bootstrap. The notebook downloads this file and runs it only if its SHA-256 matches the one written in
the notebook. It installs the current worker bundle (pinned by latest.json), starts it on localhost with a fresh random
token, opens a Cloudflare quick tunnel and shows one button, Connect to Haze. The button's link carries the tunnel
name and the token after a '#', which the browser never sends to any server."""
import hashlib
import html
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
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
SUBDOMAIN = r'[a-z0-9-]+'
VERSION_RE = re.compile(r'^\d+\.\d+\.\d+$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')


class BootError(Exception):
    """A failure with a plain message. `kind` picks which card the person sees (see Card.fail)."""

    def __init__(self, message: str, kind: str = 'error'):
        super().__init__(message)
        self.kind = kind


def _get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': 'haze-studio-colab', **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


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
        meta = json.loads(_get(latest_url))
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
    data = _get(url)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise BootError('The Haze Upscaler download was damaged. Run the cell again.', 'damaged')
    staging = Path(root) / f'.{version}.part'
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    zip_path = staging.with_suffix('.zip')
    zip_path.write_bytes(data)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(staging)  # zipfile drops absolute paths and '..' parts
    zip_path.unlink()
    staging.rename(app)
    return app


PROCS: dict = {'worker': None, 'tunnel': None}  # the two child processes, so Stop can end both
POLL_S = 5


def install_requirements(app: Path) -> None:
    """The worker's pinned requirements (the same ones for the worker and for the developer bench)."""
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(app / 'requirements.txt')], check=True)
    except (subprocess.CalledProcessError, OSError):
        raise BootError('Could not install the parts Haze Upscaler needs. Run the cell again.', 'start') from None


def start(app: Path, token: str, port: int = PORT) -> subprocess.Popen:
    install_requirements(app)
    log = (app / 'server.log').open('ab')
    # The token goes in the environment, not the command line, so it is not listed by `ps`.
    env = {**os.environ, 'HAZE_STUDIO_TOKEN': token}
    PROCS['worker'] = subprocess.Popen([sys.executable, '-m', 'haze_studio.main', '--port', str(port), '--work', str(WORK)],
                                       cwd=str(app), stdout=log, stderr=log, env=env)
    return PROCS['worker']


def wait_up(token: str, port: int = PORT, seconds: int = 90) -> None:
    for _ in range(seconds * 2):
        try:
            _get(f'http://127.0.0.1:{port}/api/status', {'Authorization': f'Bearer {token}'})
            return
        except OSError:
            time.sleep(0.5)
    raise BootError('Haze Upscaler did not start. Run the cell again.', 'start')


def tunnel(port: int = PORT) -> str:
    binary = Path('/content/cloudflared')
    if not binary.exists():
        data = _get(CLOUDFLARED_URL)
        if hashlib.sha256(data).hexdigest() != CLOUDFLARED_SHA256:
            raise BootError('The tunnel download was damaged. Run the cell again.', 'damaged')
        binary.write_bytes(data)
        binary.chmod(0o755)
    log = Path('/content/cloudflared.log')
    # Logs go to a file, never a pipe nobody reads (a full pipe stalls cloudflared).
    PROCS['tunnel'] = subprocess.Popen([str(binary), 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{port}'],
                     stdout=log.open('wb'), stderr=subprocess.STDOUT)
    for _ in range(120):
        url = tunnel_url(log.read_text(errors='replace')) if log.exists() else None
        if url:
            return url
        time.sleep(0.5)
    raise BootError('The private link did not start. Run the cell again.', 'link')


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
    'link': ('The private link could not open', 'Your GPU is fine. Only the link to it did not start.',
             ['Run the cell again.']),
    'link_lost': ('The private link stopped', 'Your GPU session is fine, but the link to it closed.', ['Run the cell again.']),
    'worker_lost': ('Haze Upscaler stopped', 'The worker on this GPU ended, so files from this session are gone.', ['Run the cell again.']),
    'start': ('Haze Upscaler did not start', 'The worker did not answer in time.', ['Run the cell again.']),
    'site': ('That site address is not allowed', 'HAZE_SITE must be https://tikhaze.com. Nothing was started.',
             ['Remove HAZE_SITE, or set it to https://tikhaze.com.', 'Press play again.']),
}
DEFAULT_ERROR = ('Something went wrong', '', ['Run the cell again.'])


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

    def begin(self, i: int) -> None:
        self.state[i], self.started[i] = 'active', self.clock()

    def finish(self, i: int) -> None:
        self.state[i] = 'done'
        self.took[i] = self.clock() - (self.started[i] if self.started[i] is not None else self.clock())
        if all(s == 'done' for s in self.state):
            self.t_end = self.clock()

    def fail(self, kind: str, message: str) -> None:
        self.state = ['failed' if s == 'active' else s for s in self.state]
        self.error = (kind, message)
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
        if self.ready:
            lines += [f'Connect to Haze: {self.link}', KEEP_OPEN]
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
        detail = WORKING[i]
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
    elif card.ready:
        head = f'<h2 class="hz-title">Your GPU is ready</h2><p class="hz-sub">Ready in {fmt_s(card.elapsed())}.</p>'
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
        self._printed = 0

    def update(self, card: Card) -> None:
        if not in_notebook():
            lines = card.text()
            for line in lines[self._printed:]:
                print(line)
            self._printed = len(lines)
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
        if proc is None:
            continue
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        except Exception:
            pass


def watch(card: Card, screen, token: str, port: int = PORT) -> None:
    """Keeps the cell alive after Ready: every few seconds it rewrites the same card with what the worker says. If the
    tunnel or the worker dies it shows that card; if the cell is interrupted it stops both and shows Stopped."""
    try:
        while True:
            for key, kind in (('tunnel', 'link_lost'), ('worker', 'worker_lost')):
                proc = PROCS.get(key)
                if proc is not None and proc.poll() is not None:
                    if kind == 'link_lost':
                        card.state[3] = 'failed'
                        card.link = None
                    else:
                        card.state[2] = 'failed'  # the worker is the step that stopped
                    card.fail(kind, ERRORS[kind][1])
                    stop_all()
                    screen.update(card)
                    return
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


def main(site: str | None = None, bundle_sha256: str = '', bundle_version: str = '', latest_url: str = LATEST_URL,
         screen=None, clock=time.monotonic) -> None:
    screen = screen or Screen()
    site = site or os.environ.get('HAZE_SITE') or DEFAULT_SITE  # test-only override; the notebook form has no field for it
    card = Card(site if site in ALLOWED_SITES else DEFAULT_SITE, clock)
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
        card.link = connect_link(card.site, tunnel(), token)
        card.finish(3)
        screen.update(card)
        watch(card, screen, token)
    except BootError as e:
        card.link = None
        card.fail(e.kind, str(e))
        stop_all()
        screen.update(card)
    except KeyboardInterrupt:
        _stopped(card, screen)
