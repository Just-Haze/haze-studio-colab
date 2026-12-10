"""Haze GPU Studio bootstrap. The notebook downloads this file and runs it only if its SHA-256 matches the one written in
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
# Where the Connect button may point. The notebook's SITE field is editable, but the token is never sent anywhere else.
ALLOWED_SITES = ('https://tikhaze.com', 'https://hazemethod.xyz')
ROOT = Path('/content/haze-studio')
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
    pass


def _get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': 'haze-studio-colab', **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def clean_site(site: str) -> str:
    """The page the button opens. Only Haze's own addresses (and localhost, for testing) are allowed."""
    site = (site or DEFAULT_SITE).strip().rstrip('/')
    if site in ALLOWED_SITES or re.fullmatch(r'http://(localhost|127\.0\.0\.1)(:\d{1,5})?', site):
        return site
    raise BootError('SITE must be https://tikhaze.com. Put it back and run the cell again.')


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
        raise BootError('This notebook is out of date. Open the latest one from tikhaze.com/gpu.')
    try:
        meta = json.loads(_get(latest_url))
        version, url, sha = meta['version'], meta['url'], meta['sha256']
    except (ValueError, KeyError, TypeError):
        raise BootError('The Haze Studio download could not be read. Run the cell again.') from None
    if not (isinstance(version, str) and VERSION_RE.fullmatch(version) and isinstance(url, str) and url.startswith(RAW_BASE)
            and isinstance(sha, str) and SHA_RE.fullmatch(sha)):
        raise BootError('The Haze Studio download looks wrong. Run the cell again.')
    if version != expected_version or sha != expected_sha256:
        raise BootError('The Haze Studio download is not the one this notebook expects. Get the latest notebook from tikhaze.com/gpu.')
    app = Path(root) / version
    if (app / 'haze_studio' / 'server.py').exists():
        return app
    data = _get(url)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise BootError('The Haze Studio download was damaged. Run the cell again.')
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


def start(app: Path, token: str, port: int = PORT) -> subprocess.Popen:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(app / 'requirements.txt')], check=True)
    log = (app / 'server.log').open('ab')
    # The token goes in the environment, not the command line, so it is not listed by `ps`.
    env = {**os.environ, 'HAZE_STUDIO_TOKEN': token}
    return subprocess.Popen([sys.executable, '-m', 'haze_studio.main', '--port', str(port), '--work', str(WORK)],
                            cwd=str(app), stdout=log, stderr=log, env=env)


def wait_up(token: str, port: int = PORT, seconds: int = 90) -> None:
    for _ in range(seconds * 2):
        try:
            _get(f'http://127.0.0.1:{port}/api/status', {'Authorization': f'Bearer {token}'})
            return
        except OSError:
            time.sleep(0.5)
    raise BootError('Haze Studio did not start. Run the cell again.')


def tunnel(port: int = PORT) -> str:
    binary = Path('/content/cloudflared')
    if not binary.exists():
        data = _get(CLOUDFLARED_URL)
        if hashlib.sha256(data).hexdigest() != CLOUDFLARED_SHA256:
            raise BootError('The tunnel download was damaged. Run the cell again.')
        binary.write_bytes(data)
        binary.chmod(0o755)
    log = Path('/content/cloudflared.log')
    # Logs go to a file, never a pipe nobody reads (a full pipe stalls cloudflared).
    subprocess.Popen([str(binary), 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{port}'],
                     stdout=log.open('wb'), stderr=subprocess.STDOUT)
    for _ in range(120):
        url = tunnel_url(log.read_text(errors='replace')) if log.exists() else None
        if url:
            return url
        time.sleep(0.5)
    raise BootError('The private link did not start. Run the cell again.')


def tunnel_url(text: str) -> str | None:
    m = re.search(rf'https://(?!api\.)({SUBDOMAIN})\.trycloudflare\.com', text)
    return m.group(0) if m else None


def connect_link(site: str, tunnel: str, token: str) -> str:
    """{site}/gpu#c={subdomain}~{token}: the fragment is read by the page and wiped, and is never sent to a server."""
    m = re.fullmatch(rf'https://({SUBDOMAIN})\.trycloudflare\.com', tunnel)
    if not m:
        raise BootError('The private link looked wrong. Run the cell again.')
    return f'{site}/gpu#c={m.group(1)}~{token}'


def render(link: str, gpu: str, gb: int) -> str:
    """The cell's output: four ticked lines, the button and the warning."""
    tick = '<span style="color:#9dff3a;margin-right:10px">&#10003;</span>'
    gpu_line = f'GPU found: {html.escape(gpu)}' + (f', {gb} GB' if gb else '')
    lines = ''.join(f'<div style="padding:3px 0">{tick}{t}</div>' for t in (
        gpu_line, 'Haze Studio downloaded and checked', 'Models ready', 'Private link open'))
    return (f'<div style="background:#0a0a0a;color:#f4f4f5;border-radius:12px;padding:20px 22px;font:14px Arial,sans-serif;max-width:520px">'
            f'<div style="font:800 20px Arial,sans-serif;letter-spacing:.08em;margin-bottom:12px">HAZE GPU STUDIO</div>'
            f'{lines}'
            f'<a href="{html.escape(link, quote=True)}" target="_blank" rel="noopener noreferrer" '
            f'style="display:inline-block;margin:16px 0 12px;padding:13px 26px;background:#f4f4f5;color:#0a0a0a;border-radius:999px;'
            f'font:800 15px Arial,sans-serif;text-decoration:none">Connect to Haze</a>'
            f'<div style="color:#a1a1aa;font-size:13px">{KEEP_OPEN}</div></div>')


def show(link: str, gpu: str, gb: int) -> None:
    try:
        from IPython.display import HTML, display
        display(HTML(render(link, gpu, gb)))
    except ImportError:
        print('Connect to Haze:', link)
        print(KEEP_OPEN)


def main(site: str = DEFAULT_SITE, bundle_sha256: str = '', bundle_version: str = '', latest_url: str = LATEST_URL) -> None:
    if not has_gpu():
        print(NO_GPU)  # no tunnel, no download: nothing starts on a CPU session
        return
    try:
        site = clean_site(site)
        print('Getting Haze Studio ready…')
        app = install(latest_url, ROOT, bundle_sha256, bundle_version)
        token = secrets.token_urlsafe(32)
        start(app, token)
        wait_up(token)
        link = connect_link(site, tunnel(), token)
        name, gb = gpu_info()
        show(link, name, gb)
    except BootError as e:
        print(e)
