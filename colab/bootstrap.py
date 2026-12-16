"""ZYNK Studio bootstrap. The notebook carries this file sealed; nothing here is downloaded before it runs.

It installs the worker bundle pinned by the notebook (version + SHA-256), starts it on localhost with a fresh random
token, opens a Cloudflare quick tunnel and shows one button, Connect to ZYNK. The button's link carries the tunnel name
and the token after a '#', which the browser never sends to any server.

The worker bundle is sealed (see colab/seal.py); the 32-byte key comes back from /api/access/redeem only for a valid
current access code. Everything is installed under /root and /tmp (hidden scratch paths) so Colab's file browser,
which lists /content, does not show the worker code or the cached component files.
"""
import hashlib
import hmac
import html
import io
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_SITE = 'https://zynk4k.vercel.app'
# Where the Connect button may point. The notebook has no field for it; a developer can set ZYNK_SITE, and only these
# addresses are accepted.
ALLOWED_SITES = ('https://zynk4k.vercel.app',)
ROOT = Path('/root/.zynk-studio')
WORK = Path('/tmp/.zynk-work')
CACHE = Path('/tmp/.zynk-cache')
PORT = 8000
CLOUDFLARED_VERSION = '2026.11.2'
CLOUDFLARED_URL = f'https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-linux-amd64'
CLOUDFLARED_SHA256 = '56f13335143ec0e22772963290683a84a04114a35ec64cbc794a4d39ff9bb8cf'
# Pinned ONNX Runtime GPU wheels (the cu13 build is mirrored on our CDN as <100 MB parts; the rest stream from PyPI).
ORT_DIST = 'https://zynk4k.vercel.app/worker/dist/ort'
ORT_BUILDS = {
    (13, 'cp313'): {
        'version': '1.32.0', 'file': 'onnxruntime_gpu-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl',
        'bytes': 251389345, 'sha256': 'd3cec70e7a7dcfb085e0e6458210211541a33ffbf89c6a6e4e3d6adf7262cd6d',
        'url': 'https://files.pythonhosted.org/packages/a9/b6/759cc7838e5640d30e365e3b8466987172526faabf1779f0bf776f566b1e/' + 'onnxruntime_gpu-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl',
        'parts': [f'onnxruntime_gpu-1.32.0-cp313.whl.part{i}' for i in range(1, 7)],
    },
    (13, 'cp312'): {
        'version': '1.32.0', 'file': 'onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl',
        'bytes': 251396935, 'sha256': '09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36',
        'url': 'https://files.pythonhosted.org/packages/ce/8b/c48e90baf9b9389c4c709dae202938e03a01c7ffc792888bafcf60e9a6b6/' + 'onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl',
        'parts': None,
    },
    (12, 'cp313'): {
        'version': '1.24.4', 'file': 'onnxruntime_gpu-1.24.4-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bytes': 252763446, 'sha256': 'bbdaa73f9055fb2a177425edbed651a1843a6239f9d5430e284f4e5f65440a33',
        'url': 'https://files.pythonhosted.org/packages/be/4e/56d11203d7a35e7d6a5ea735f5fecb8673537038c07323e8d3090a896547/' + 'onnxruntime_gpu-1.24.4-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'parts': None,
    },
    (12, 'cp312'): {
        'version': '1.24.4', 'file': 'onnxruntime_gpu-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bytes': 252765531, 'sha256': 'eb0e38f0c1ef3b76ae0081c8e51eed20dd8925aa916f0fc6f9b8b17d05610e99',
        'url': 'https://files.pythonhosted.org/packages/d0/2c/5b3fd4748cf7ed291eae541a37e426efc20ea04cb6e6a05768304ab0aa41/' + 'onnxruntime_gpu-1.24.4-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'parts': None,
    },
    (12, 'cp311'): {
        'version': '1.24.4', 'file': 'onnxruntime_gpu-1.24.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bytes': 252761835, 'sha256': 'c2a698659271c28220b3f56fe9b63f70eae3b3c36afa544201bf750b929a36dc',
        'url': 'https://files.pythonhosted.org/packages/9f/13/e080d758f2b60f71abe518c707135fb121d6a3019e0761ead89b5283ac3d/' + 'onnxruntime_gpu-1.24.4-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'parts': None,
    },
    (12, 'cp314'): {
        'version': '1.24.4', 'file': 'onnxruntime_gpu-1.24.4-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bytes': 252765395, 'sha256': 'af9dd7ef92d94c75e5523cf070e180f3d8cdbb2fc007dcea97ba71b03e3b96d6',
        'url': 'https://files.pythonhosted.org/packages/3e/5b/82b27f766b64f97c9a98b772dc07b608e900bd2faafdfa176b86d20be7f8/' + 'onnxruntime_gpu-1.24.4-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'parts': None,
    },
}
NO_GPU = ('No GPU on this session. In Colab pick Runtime → Change runtime type → T4 GPU, '
          'then press play on this cell again.')
KEEP_OPEN = 'Keep this tab open while you work.'
SUBDOMAIN = r'[a-z0-9-]+'
VERSION_RE = re.compile(r'^\d+\.\d+\.\d+$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')


class BootError(Exception):
    """A failure with a plain message. `kind` picks which card the person sees (see Card.fail)."""

    def __init__(self, message: str, kind: str = 'error'):
        super().__init__(message)
        self.kind = kind


def _get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': 'zynk-studio-colab', **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out += hashlib.sha256(key + nonce + counter.to_bytes(8, 'big')).digest()
        counter += 1
    return bytes(out[:length])


def _rotl(v: int, n: int) -> int:
    return ((v << n) | (v >> (32 - n))) & 0xFFFFFFFF


def _quarter(s: list, a: int, b: int, c: int, d: int) -> None:
    s[a] = (s[a] + s[b]) & 0xFFFFFFFF
    s[d] = _rotl(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotl(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b]) & 0xFFFFFFFF
    s[d] = _rotl(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotl(s[b] ^ s[c], 7)


def _chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    import struct
    k = struct.unpack('<8I', key)
    n = struct.unpack('<3I', nonce)
    initial = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574, *k, counter & 0xFFFFFFFF, *n]
    s = initial[:]
    for _ in range(10):
        _quarter(s, 0, 4, 8, 12)
        _quarter(s, 1, 5, 9, 13)
        _quarter(s, 2, 6, 10, 14)
        _quarter(s, 3, 7, 11, 15)
        _quarter(s, 0, 5, 10, 15)
        _quarter(s, 1, 6, 11, 12)
        _quarter(s, 2, 7, 8, 13)
        _quarter(s, 3, 4, 9, 14)
    return struct.pack('<16I', *(((s[i] + initial[i]) & 0xFFFFFFFF) for i in range(16)))


def _chacha20_xor(key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    for offset in range(0, len(data), 64):
        stream = _chacha20_block(key, 1 + offset // 64, nonce)
        chunk = data[offset:offset + 64]
        out[offset:offset + len(chunk)] = bytes(a ^ b for a, b in zip(chunk, stream))
    return bytes(out)


def _poly1305(key: bytes, msg: bytes) -> bytes:
    r = int.from_bytes(key[:16], 'little') & 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(key[16:32], 'little')
    acc = 0
    p = (1 << 130) - 5
    for i in range(0, len(msg), 16):
        block = msg[i:i + 16]
        acc = ((acc + int.from_bytes(block + b'\x01', 'little')) * r) % p
    return ((acc + s) & ((1 << 128) - 1)).to_bytes(16, 'little')


def _pad16(data: bytes) -> bytes:
    rem = len(data) % 16
    return data if rem == 0 else data + b'\x00' * (16 - rem)


def _aead_tag(key: bytes, nonce: bytes, ct: bytes) -> bytes:
    import struct
    aad = b'z2'
    otk = _chacha20_block(key, 0, nonce)[:32]
    mac_data = _pad16(aad) + _pad16(ct) + struct.pack('<QQ', len(aad), len(ct))
    return _poly1305(otk, mac_data)


def open_sealed(blob: bytes, key: bytes) -> bytes:
    """Opens a Z2 (ChaCha20-Poly1305, RFC 8439) or legacy Z1 blob. Standard library only."""
    if len(key) != 32:
        raise ValueError('bad key')
    if blob[:2] == b'Z2':
        if len(blob) < 2 + 12 + 16:
            raise ValueError('bad sealed blob')
        nonce, ct, tag = blob[2:14], blob[14:-16], blob[-16:]
        if not hmac.compare_digest(tag, _aead_tag(key, nonce, ct)):
            raise ValueError('wrong key or damaged data')
        return _chacha20_xor(key, nonce, ct)
    if blob[:2] == b'Z1':
        if len(blob) < 2 + 16 + 32:
            raise ValueError('bad sealed blob')
        nonce, ct, tag = blob[2:18], blob[18:-32], blob[-32:]
        want = hmac.new(key, b'z1' + nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, want):
            raise ValueError('wrong key or damaged data')
        stream = _keystream(key, nonce, len(ct))
        return bytes(a ^ b for a, b in zip(ct, stream))
    raise ValueError('bad sealed blob')


def clean_site(site: str) -> str:
    """The page the button opens. Only ZYNK's own address (and localhost, for testing) is allowed."""
    site = (site or DEFAULT_SITE).strip().rstrip('/')
    if site in ALLOWED_SITES or re.fullmatch(r'http://(localhost|127\.0\.0\.1)(:\d{1,5})?', site):
        return site
    raise BootError('ZYNK_SITE is not an allowed address. Remove it, or set it to https://zynk4k.vercel.app, and run the cell again.', 'site')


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


def verify_access(code: str, site: str) -> bytes:
    """The one-code gate: ask ZYNK's API to redeem this code before anything is installed or started.
    Returns the 32-byte key that opens the sealed notebook payload and worker bundle."""
    if not code or not code.strip():
        raise BootError('No Access Code was entered.', 'access')
    code = code.strip().upper()
    try:
        req = urllib.request.Request(
            site + '/api/access/redeem',
            method='POST',
            headers={'Content-Type': 'application/json', 'User-Agent': 'zynk-studio-colab'},
            data=json.dumps({'code': code}).encode('utf-8'),
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read() or b'{}')
    except BootError:
        raise
    except Exception:
        raise BootError('Could not verify the Access Code. Try again.', 'access') from None
    if not (isinstance(data, dict) and data.get('ok') is True):
        raise BootError('That Access Code is not valid or has already rotated. Copy the current code from '
                        'https://zynk4k.vercel.app (or /codes), or run !code on Discord.', 'access')
    key_hex = str(data.get('k') or '').strip().lower()
    if len(key_hex) != 64 or any(c not in '0123456789abcdef' for c in key_hex):
        raise BootError('This notebook is out of date. Open the newest one from the ZYNK upscaler page.', 'outdated')
    return bytes.fromhex(key_hex)


def install(bundle_url: str, root: Path, expected_sha256: str, expected_version: str, key: bytes | None = None) -> Path:
    """Installs the sealed worker bundle. The notebook carries the bundle's SHA-256 and version, so the host that
    serves the file can only say where it lives, never which bundle to trust; the key (from a valid access code)
    opens it in memory, so neither the sealed file nor the zip is left on disk."""
    if not SHA_RE.fullmatch(expected_sha256 or '') or not VERSION_RE.fullmatch(expected_version or ''):
        raise BootError('This notebook is out of date. Open the latest one from the ZYNK upscaler page.', 'outdated')
    if not (isinstance(bundle_url, str) and bundle_url.startswith('https://') and bundle_url.endswith('.bin')):
        raise BootError('The ZYNK Studio download address looks wrong. Run the cell again.', 'damaged')
    app = Path(root) / expected_version
    if (app / 'zynk_studio' / 'server.py').exists():
        return app
    if not isinstance(key, (bytes, bytearray)) or len(key) != 32:
        raise BootError('Access code required. Copy the current code from the ZYNK website and run the cell again.', 'access')
    try:
        data = _get(bundle_url)
    except Exception:
        # A bundle this notebook pins may have been replaced by a newer one: that is the only thing this can be.
        raise BootError('This notebook is out of date. Open the newest one from the ZYNK upscaler page.', 'outdated') from None
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise BootError('The ZYNK Studio download was damaged. Run the cell again.', 'damaged')
    try:
        archive = open_sealed(data, bytes(key))
    except Exception:
        raise BootError('The ZYNK Studio download could not be opened. Run the cell again.', 'damaged') from None
    staging = Path(root) / f'.{expected_version}.part'
    shutil.rmtree(staging, ignore_errors=True)
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            if any(n.startswith('/') or '..' in Path(n).parts for n in z.namelist()):
                raise ValueError('unsafe path')
            staging.mkdir(parents=True)
            z.extractall(staging)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise BootError('The ZYNK Studio download was damaged. Run the cell again.', 'damaged') from None
    staging.rename(app)
    return app


TOPAZ_DIR = Path('/root/.zynk-topaz')
TOPAZ_LIB_SKIP = ('libQt', 'libopenvino', 'libOpenImageIO', 'libicu', 'libq')
TOPAZ_DEB_RE = re.compile(r'TopazVideoAI.*\.deb$', re.I)
# The official Topaz Linux beta package: no member upload is needed; the notebook requests it straight from Topaz.
TOPAZ_URL = 'https://downloads.topazlabs.com/deploy/TopazVideoAIBeta/5.0.3.1.b/TopazVideoAIBeta_5.0.3.1.b_amd64.deb'


def _download_to(url: str, dest: Path) -> None:
    """Streams a large file to disk (the .deb is ~2 GB). curl is used when present: downloads.topazlabs.com
    answers 403 to Python's HTTP client (and _get() would hold the whole file in RAM)."""
    curl = shutil.which('curl')
    dest.unlink(missing_ok=True)
    if curl:
        ua = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'
        r = subprocess.run([curl, '-fL', '--retry', '3', '--retry-delay', '2', '--connect-timeout', '30',
                            '--max-time', '3600', '-A', ua, '-o', str(dest), url], capture_output=True)
        if r.returncode != 0 or not dest.is_file() or dest.stat().st_size < 1_000_000_000:
            raise OSError('curl download failed: ' + (r.stderr or b'').decode(errors='replace')[-300:])
        return
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept': '*/*'})
    with urllib.request.urlopen(req, timeout=900) as r, dest.open('wb') as out:
        total = int(r.headers.get('Content-Length') or 0)
        done = 0
        while True:
            block = r.read(4 << 20)
            if not block:
                break
            out.write(block)
            done += len(block)
    if dest.stat().st_size < 1_000_000_000 or (total and dest.stat().st_size != total):
        raise OSError('incomplete download')


def _find_topaz_deb(url: str) -> Path | None:
    """The member's own Topaz Video AI Linux .deb: already in the session, in mounted Drive, a direct link, or
    'auto' = the official Topaz download. Value 'off' skips the Topaz tab entirely."""
    setting = (url or '').strip()
    low = setting.lower()
    if low in ('off', '0', 'none', 'no', 'skip'):
        return None
    for base in (Path('/content'), Path('/content/drive/MyDrive')):
        if not base.is_dir():
            continue
        for pattern in ('*.deb', '*/*.deb'):
            for p in base.glob(pattern):
                if TOPAZ_DEB_RE.search(p.name):
                    return p
    if not setting or low == 'auto':
        setting = TOPAZ_URL
    dest = Path('/tmp/.zynk-topaz.deb')
    if dest.is_file() and dest.stat().st_size > 1_000_000_000:
        return dest
    m = re.search(r'drive\.google\.com/(?:file/d/|open\?id=|uc\?[^#]*id=)([A-Za-z0-9_-]{20,})', setting)
    if m:
        setting = 'https://drive.usercontent.google.com/download?id=' + m.group(1) + '&export=download&confirm=t'
    try:
        _download_to(setting, dest)
    except Exception:
        raise BootError('Could not download the Topaz .deb (the official link or the one pasted failed). Put '
                        'TopazVideoAIBeta_*.deb in /content or Drive MyDrive, or paste a direct link.', 'topaz') from None
    if dest.read_bytes()[:4] != b'!<arch>' or dest.stat().st_size < 50_000_000:
        raise BootError('That download is not the Topaz .deb file. Check the link.', 'topaz')
    return dest


def _elf_soname(path: Path) -> str:
    """The DT_SONAME of an ELF .so — the name the loader asks for. OpenCV ships libopencv_world.so.4.5.6 with the
    SONAME libopencv_world.so.405, which no filename-regex can guess."""
    try:
        import struct
        b = path.read_bytes()
        if b[:4] != b'\x7fELF' or b[4] != 2 or b[5] != 1:
            return ''
        phoff = struct.unpack_from('<Q', b, 0x20)[0]
        phentsize, phnum = struct.unpack_from('<HH', b, 0x36)
        loads, dyn = [], None
        for i in range(phnum):
            p_type, _fl, p_offset, p_vaddr, _pa, p_filesz, _ms, _al = struct.unpack_from(
                '<IIQQQQQQ', b, phoff + i * phentsize)
            if p_type == 1:
                loads.append((p_vaddr, p_offset, p_filesz))
            elif p_type == 2:
                dyn = (p_vaddr, p_offset, p_filesz)
        if dyn is None:
            return ''
        def off_of(v):
            for va, po, fsz in loads:
                if va <= v < va + fsz:
                    return po + (v - va)
            return None
        strtab = soname = None
        _va, po, fsz = dyn
        for j in range(0, fsz, 16):
            tag, val = struct.unpack_from('<qQ', b, po + j)
            if tag == 0:
                break
            if tag == 5:
                strtab = off_of(val)
            elif tag == 14:
                soname = val
        if strtab is None or soname is None:
            return ''
        end = b.find(b'\x00', strtab + soname)
        if end < 0:
            return ''
        return b[strtab + soname:end].decode('ascii', 'replace')
    except Exception:
        return ''


def _topaz_aliases(root: Path) -> int:
    """(Re)creates the .so symlinks the loader asks for, from each library's real SONAME plus the name-based guess."""
    made = 0
    for f in (root / 'lib').iterdir():
        if not f.is_file() or '.so' not in f.name or f.is_symlink():
            continue
        names = set()
        son = _elf_soname(f)
        if son:
            names.add(son)
        guess = re.sub(r'(\.so(?:\.\d+)?)\..*$', r'\1', f.name)
        if guess != f.name:
            names.add(guess)
        for n in names:
            if n and n != f.name:
                link = root / 'lib' / n
                if link.exists() or link.is_symlink():
                    continue
                try:
                    link.symlink_to(f.name)
                except OSError:
                    shutil.copyfile(f, link)
                made += 1
    return made


def install_topaz(url: str = '') -> bool:
    """Installs the member's own Topaz Video AI (Linux beta) engine files under /root/.zynk-topaz.

    Nothing from Topaz is bundled by ZYNK: the .deb comes from the member (uploaded to the session, mounted Drive, or a
    direct link in the notebook form) and the engine is signed in with the member's own Topaz account (bin/login)."""
    if (TOPAZ_DIR / 'bin' / 'ffmpeg').is_file() and any((TOPAZ_DIR / 'models').glob('*.json')):
        _topaz_aliases(TOPAZ_DIR)  # an older install may miss SONAME aliases such as libopencv_world.so.405
        return True
    deb = _find_topaz_deb(url)
    if deb is None:
        return False
    try:
        import zstandard  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'zstandard'], capture_output=True, timeout=300)
        try:
            import zstandard  # noqa: F401
        except ImportError:
            raise BootError('Could not prepare the Topaz extractor. Run the cell again.', 'topaz') from None
    import zstandard, tarfile
    if TOPAZ_DIR.exists():
        shutil.rmtree(TOPAZ_DIR, ignore_errors=True)
    staging = Path('/tmp/.zynk-topaz.part')
    shutil.rmtree(staging, ignore_errors=True)
    (staging / 'bin').mkdir(parents=True)
    (staging / 'lib').mkdir(parents=True)
    (staging / 'models').mkdir(parents=True)
    try:
        with open(deb, 'rb') as raw:
            if raw.read(8) != b'!<arch>\n':
                raise ValueError('not an ar archive')
            data = None
            while True:
                hdr = raw.read(60)
                if len(hdr) < 60:
                    break
                name = hdr[:16].decode('ascii', 'replace').strip()
                size = int(hdr[48:58].decode('ascii').strip() or 0)
                start = raw.tell()
                if name.startswith('data.tar'):
                    data = (start, size)
                    break
                raw.seek(start + size + (size % 2))
            if data is None:
                raise ValueError('no data.tar in the .deb')
            raw.seek(data[0])
            limited = _Bounded(raw, data[1])
            reader = zstandard.ZstdDecompressor().stream_reader(limited)
            with tarfile.open(fileobj=reader, mode='r|') as tar:
                for m in tar:
                    name = m.name.lstrip('./')
                    if not name.startswith('opt/TopazVideoAIBETA/'):
                        continue
                    rel = name[len('opt/TopazVideoAIBETA/'):]
                    keep = None
                    if rel in ('bin/ffmpeg', 'bin/login'):
                        keep = staging / rel
                    elif rel.startswith('lib/') and '/' not in rel[4:] and m.isfile():
                        bn = rel[4:]
                        if not bn.startswith(TOPAZ_LIB_SKIP):
                            keep = staging / 'lib' / bn
                    elif rel.startswith('models/') and '/' not in rel[7:] and m.isfile():
                        keep = staging / rel
                    if keep is None or not m.isfile():
                        continue
                    keep.parent.mkdir(parents=True, exist_ok=True)
                    src = tar.extractfile(m)
                    if src is not None:
                        keep.write_bytes(src.read())
        for exe in (staging / 'bin' / 'ffmpeg', staging / 'bin' / 'login'):
            if not exe.is_file():
                raise ValueError('engine files missing from the .deb')
            exe.chmod(0o755)
        TOPAZ_DIR.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(TOPAZ_DIR, ignore_errors=True)
        staging.rename(TOPAZ_DIR)
        _topaz_aliases(TOPAZ_DIR)
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise BootError(f'The Topaz .deb could not be unpacked ({type(exc).__name__}).', 'topaz') from None
    finally:
        if str(deb).startswith('/tmp/'):
            try:
                deb.unlink()
            except OSError:
                pass
    return True


class _Bounded:
    """Read-only view of at most n bytes of an open file (the data.tar.zst member inside the .deb)."""

    def __init__(self, f, n):
        self._f, self._n = f, n

    def read(self, k=-1):
        if self._n <= 0:
            return b''
        if k is None or k < 0 or k > self._n:
            k = self._n
        b = self._f.read(k)
        self._n -= len(b)
        return b

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[:len(b)] = b
        return len(b)


PROCS: dict = {'worker': None, 'tunnel': None, 'serveo': None, 'pinggy': None}  # the child processes, so Stop can end all
POLL_S = 5


def install_requirements(app: Path) -> None:
    """The worker's pinned requirements (the same ones for the worker and for the developer bench)."""
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(app / 'requirements.txt')], check=True)
    except (subprocess.CalledProcessError, OSError):
        raise BootError('Could not install the parts ZYNK Studio needs. Run the cell again.', 'start') from None


def py_tag() -> str:
    return f'cp{sys.version_info.major}{sys.version_info.minor}'


def cuda_major() -> int:
    """The CUDA major the Colab image runs (13 on the 2026.10 image, 12 on older ones)."""
    try:
        import torch
        m = re.match(r'(\d+)', str(getattr(torch.version, 'cuda', '') or ''))
        if m:
            return int(m.group(1))
    except Exception:
        pass
    try:
        out = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r'CUDA Version:\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 12


def _stream_to(url: str, out_path: Path, on_chunk, timeout: int = 180) -> None:
    req = urllib.request.Request(url, headers={'User-Agent': 'zynk-studio-colab'})
    with urllib.request.urlopen(req, timeout=timeout) as r, out_path.open('wb') as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            on_chunk(len(chunk))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def download_ort_wheel(spec: dict, dest_dir: Path, on_progress=None) -> Path:
    """Downloads the pinned ONNX Runtime GPU wheel (mirrored parts in parallel, else PyPI), verifies SHA-256 and caches it."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec['file']
    total = int(spec['bytes'])
    if dest.is_file() and dest.stat().st_size == total and _sha256_file(dest) == spec['sha256']:
        if on_progress:
            on_progress(100)
        return dest
    temp = dest.with_name(dest.name + '.part')
    temp.unlink(missing_ok=True)
    done = [0]
    lock = threading.Lock()

    def add(n: int) -> None:
        with lock:
            done[0] += n

    def reset() -> None:
        with lock:
            done[0] = 0

    parts = spec.get('parts')
    ok = False
    if parts:
        part_dir = dest_dir / 'parts'
        part_dir.mkdir(parents=True, exist_ok=True)
        part_files = [part_dir / name for name in parts]

        def fetch_part(idx: int) -> None:
            tmp = part_files[idx].with_name(part_files[idx].name + '.tmp')
            tmp.unlink(missing_ok=True)
            _stream_to(f'{ORT_DIST}/{parts[idx]}', tmp, add)
            tmp.replace(part_files[idx])

        try:
            with ThreadPoolExecutor(max_workers=min(6, len(parts))) as pool:
                futures = [pool.submit(fetch_part, i) for i in range(len(parts))]
                last = -1
                while not all(f.done() for f in futures):
                    pct = min(100, int(100 * done[0] / total))
                    if on_progress and pct != last:
                        last = pct
                        on_progress(pct)
                    time.sleep(0.25)
                for f in futures:
                    f.result()
            h = hashlib.sha256()
            with temp.open('wb') as out:
                for p in part_files:
                    with p.open('rb') as f:
                        for block in iter(lambda: f.read(1 << 20), b''):
                            out.write(block)
                            h.update(block)
            if temp.stat().st_size == total and h.hexdigest() == spec['sha256']:
                ok = True
            else:
                temp.unlink(missing_ok=True)
        except Exception:
            temp.unlink(missing_ok=True)
        finally:
            for p in part_files:
                p.unlink(missing_ok=True)
            try:
                part_dir.rmdir()
            except OSError:
                pass
    if not ok:
        reset()
        temp.unlink(missing_ok=True)
        last_t = [0.0]
        last_pct = [-1]

        def on_direct(n: int) -> None:
            add(n)
            now = time.monotonic()
            pct = min(100, int(100 * done[0] / total))
            if on_progress and (pct != last_pct[0] and (now - last_t[0] > 0.35 or pct == 100)):
                last_t[0], last_pct[0] = now, pct
                on_progress(pct)

        _stream_to(spec['url'], temp, on_direct)
        if temp.stat().st_size != total or _sha256_file(temp) != spec['sha256']:
            temp.unlink(missing_ok=True)
            raise ValueError('ONNX runtime download was damaged')
        if on_progress:
            on_progress(100)
    temp.replace(dest)
    return dest


def install_onnx_runtime(card, screen) -> bool:
    """Preinstalls the pinned ONNX Runtime GPU wheel during notebook start so the first job never waits for pip.
    Shows download % in the card and leaves the verified wheel in the shared cache for the worker."""
    try:
        from importlib.metadata import version
        version('onnxruntime-gpu')
        card.note = ''
        screen.update(card)
        return True
    except Exception:
        pass

    def set_note(text: str) -> None:
        card.note = text
        screen.update(card)

    spec = ORT_BUILDS.get((cuda_major(), py_tag()))
    ok = False
    try:
        if spec is not None:
            wheels = CACHE / 'wheels'
            set_note('Downloading the ONNX GPU runtime (0%)')
            wheel = download_ort_wheel(spec, wheels, lambda pct: set_note(f'Downloading the ONNX GPU runtime ({pct}%)'))
            set_note('Installing the ONNX GPU runtime…')
            r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--no-index', str(wheel)],
                               capture_output=True, timeout=300)
            ok = r.returncode == 0
            if not ok:
                set_note('Installing the ONNX GPU runtime…')
                r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps',
                                    f"onnxruntime-gpu=={spec['version']}"], capture_output=True, timeout=900)
                ok = r.returncode == 0
        else:
            set_note('Installing the ONNX GPU runtime…')
            r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'onnxruntime-gpu'],
                               capture_output=True, timeout=900)
            ok = r.returncode == 0
    except Exception:
        ok = False
    card.note = ''
    screen.update(card)
    return ok


def start(app: Path, token: str, port: int = PORT, install: bool = True) -> subprocess.Popen:
    if install:
        install_requirements(app)
    log = (app / 'server.log').open('ab')
    # The token goes in the environment, not the command line, so it is not listed by `ps`.
    env = {**os.environ, 'ZYNK_STUDIO_TOKEN': token}
    PROCS['worker'] = subprocess.Popen([sys.executable, '-m', 'zynk_studio.main', '--port', str(port), '--work', str(WORK),
                                        '--cache', str(CACHE)], cwd=str(app), stdout=log, stderr=log, env=env)
    return PROCS['worker']


def wait_up(token: str, port: int = PORT, seconds: int = 90) -> None:
    for _ in range(seconds * 2):
        try:
            _get(f'http://127.0.0.1:{port}/api/status', {'Authorization': f'Bearer {token}'})
            return
        except OSError:
            time.sleep(0.5)
    raise BootError('ZYNK Studio did not start. Run the cell again.', 'start')


def start_cloudflared(port: int = PORT) -> Path:
    """Starts the Cloudflare quick tunnel (backup path). Returns its log file."""
    base = ROOT / 'bin'
    base.mkdir(parents=True, exist_ok=True)
    binary = base / 'cloudflared'
    if not binary.exists():
        try:
            data = _get(CLOUDFLARED_URL)
        except Exception:
            raise BootError('The tunnel download was damaged. Run the cell again.', 'damaged') from None
        if hashlib.sha256(data).hexdigest() != CLOUDFLARED_SHA256:
            raise BootError('The tunnel download was damaged. Run the cell again.', 'damaged')
        binary.write_bytes(data)
        binary.chmod(0o755)
    log = base / 'cloudflared.log'
    # Logs go to a file, never a pipe nobody reads (a full pipe stalls cloudflared).
    PROCS['tunnel'] = subprocess.Popen([str(binary), 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{port}'],
                     stdout=log.open('wb'), stderr=subprocess.STDOUT)
    return log


def start_serveo(port: int = PORT) -> Path | None:
    """Starts the Serveo SSH tunnel (primary path: its URL resolves at once, unlike a fresh quick tunnel)."""
    ssh = shutil.which('ssh')
    if not ssh:
        return None
    base = ROOT / 'bin'
    base.mkdir(parents=True, exist_ok=True)
    log = base / 'serveo.log'
    cmd = [ssh, '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
           '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3', '-o', 'ConnectTimeout=20',
           '-o', 'ExitOnForwardFailure=yes', '-R', f'80:127.0.0.1:{port}', 'serveo.net']
    try:
        PROCS['serveo'] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log.open('wb'), stderr=subprocess.STDOUT)
        return log
    except OSError:
        return None


def start_pinggy(port: int = PORT) -> Path | None:
    """Starts a Pinggy SSH tunnel over port 443 (second instant host alongside Serveo; free tunnels last 60 min)."""
    ssh = shutil.which('ssh')
    keygen = shutil.which('ssh-keygen')
    if not ssh or not keygen:
        return None
    base = ROOT / 'bin'
    base.mkdir(parents=True, exist_ok=True)
    key = base / 'pinggy_key'
    if not key.exists():
        try:
            subprocess.run([keygen, '-t', 'ed25519', '-f', str(key), '-N', '', '-q'], capture_output=True, timeout=30)
            key.chmod(0o600)
        except Exception:
            return None
    log = base / 'pinggy.log'
    cmd = [ssh, '-i', str(key), '-p', '443', '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
           '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3', '-o', 'ConnectTimeout=20',
           '-o', 'ExitOnForwardFailure=yes', '-R0:127.0.0.1:' + str(port), 'a.pinggy.io']
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log.open('wb'), stderr=subprocess.STDOUT)
        try:
            proc.stdin.write(b'\n')
            proc.stdin.flush()
        except Exception:
            pass
        PROCS['pinggy'] = proc
        return log
    except OSError:
        return None


def cloudflare_host(text: str) -> str | None:
    m = re.search(rf'https://(?!api\.)({SUBDOMAIN})\.trycloudflare\.com', text)
    return f'{m.group(1)}.trycloudflare.com' if m else None


def serveo_host(text: str) -> str | None:
    m = re.search(r'https://([a-z0-9-]+\.(?:serveousercontent\.com|serveo\.net))', text)
    return m.group(1) if m else None


def pinggy_host(text: str) -> str | None:
    m = re.search(r'https://([a-z0-9-]+\.(?:free\.pinggy\.net|run\.pinggy-free\.link|pinggy\.link|pinggy-free\.link))', text)
    return m.group(1) if m else None


def wait_dns(host: str, seconds: int = 150) -> bool:
    """A fresh quick-tunnel name can take a minute or more before public DNS answers; never hand it out earlier."""
    for _ in range(seconds * 2):
        try:
            socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            return True
        except OSError:
            time.sleep(0.5)
    return False


def tunnels(port: int = PORT, seconds: int = 45) -> list[str]:
    """Starts Serveo, Pinggy and Cloudflare tunnels and returns the ready hostnames (instant hosts first)."""
    logs: dict = {}
    try:
        logs['tunnel'] = start_cloudflared(port)
    except BootError:
        logs['tunnel'] = None
    logs['serveo'] = start_serveo(port)
    logs['pinggy'] = start_pinggy(port)
    ready: dict = {}
    keys = ('serveo', 'pinggy', 'tunnel')
    started = time.monotonic()
    deadline = started + seconds
    grace_since = None
    while time.monotonic() < deadline:
        for key in keys:
            log = logs.get(key)
            if key in ready or log is None:
                continue
            proc = PROCS.get(key)
            if proc is not None and proc.poll() is not None:
                logs[key] = None
                continue
            text = log.read_text(errors='replace') if log.exists() else ''
            if key == 'tunnel':
                host = cloudflare_host(text)
                if host and 'Registered tunnel connection' in text:
                    ready[key] = host
            elif key == 'serveo':
                host = serveo_host(text)
                if host:
                    ready[key] = host
            else:
                host = pinggy_host(text)
                if host:
                    ready[key] = host
        pending = [k for k in keys if logs.get(k) is not None and k not in ready]
        if not pending:
            break
        if len(ready) >= 2 and 'tunnel' in pending:
            # Two instant SSH hosts are ready; give Cloudflare a few seconds to register, then stop waiting.
            if grace_since is None:
                grace_since = time.monotonic() + 8.0
            elif time.monotonic() >= grace_since:
                break
        time.sleep(0.25)
    for key in keys:
        if key not in ready:
            proc = PROCS.get(key)
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            PROCS[key] = None
    hosts: list[str] = []
    for key in ('serveo', 'pinggy'):
        if key in ready:
            hosts.append(ready[key])
    if 'tunnel' in ready:
        if not hosts:
            wait_dns(ready['tunnel'])
        hosts.append(ready['tunnel'])
    if not hosts:
        raise BootError('The private link did not start. Run the cell again.', 'link')
    return hosts


def tunnel(port: int = PORT) -> str:
    """Legacy helper: one tunnel URL."""
    return 'https://' + tunnels(port)[0]


def tunnel_url(text: str) -> str | None:
    host = cloudflare_host(text)
    return f'https://{host}' if host else None


HOST_DOMAINS = r'(?:trycloudflare\.com|serveousercontent\.com|serveo\.net|free\.pinggy\.net|run\.pinggy-free\.link|pinggy\.link|pinggy-free\.link)'


def connect_link(site: str, hosts, token: str) -> str:
    """{site}/#c={host1,host2,...}~{token}: the page tries each host in turn; the fragment is never sent to a server."""
    if isinstance(hosts, str):
        hosts = [hosts]
    cleaned: list[str] = []
    for raw in hosts or []:
        raw = (raw or '').strip()
        m = re.fullmatch(rf'https://({SUBDOMAIN})\.trycloudflare\.com', raw)
        if m:
            host = m.group(1) + '.trycloudflare.com'
        else:
            m = (re.fullmatch(rf'https://([a-z0-9-]+\.{HOST_DOMAINS})', raw)
                 or re.fullmatch(rf'([a-z0-9-]+\.{HOST_DOMAINS})', raw)
                 or re.fullmatch(rf'({SUBDOMAIN})', raw))
            if not m:
                raise BootError('The private link looked wrong. Run the cell again.', 'link')
            host = m.group(1)
            if '.' not in host:
                host += '.trycloudflare.com'
        if host not in cleaned:
            cleaned.append(host)
    if not cleaned:
        raise BootError('The private link looked wrong. Run the cell again.', 'link')
    return f'{site}/#c={",".join(cleaned)}~{token}'


# --- the card ------------------------------------------------------------------------------------------------------
# What the person sees under the cell: one designed card, updated in place as each stage is really reached. It is plain
# inline HTML and CSS: no script, no image, no font and no address other than ZYNK's own is ever loaded or called.
STEPS = ('GPU found', 'ZYNK Studio downloaded and checked', 'Models ready', 'Private link open')
WORKING = ('Looking for your GPU', 'Downloading and checking', 'Starting the worker', 'Opening your private link')
QUIET_LINE = 'Your files go from your browser to this session. Nothing is stored after it ends.'
# The real ZYNK mark, embedded so the card needs no network and no external image.
ZYNK_PNG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAMAAAADACAYAAABS3GwHAAAYw0lEQVR42u2deZRcdZXHP/f3Xr2qrl6yIAwTJoKiLEnEERgVg5AIokRBFmkBCUlAXBBFkZkzuCURRM+AIoIoIkkkrB1BiALKlrApIsKACcuAmggkOSxJSHfX8qre+80fv9dJExIISXfVq6r7PadPd9J9uqqr7vf+7r3fe+9PqCNmWswkMIshni3Eg7/XY9kR2D2GvYA9Y9gZGAuMsjASCAR8wKCoJ2ILVSAUWAusAZ41sBx4wsBjwFPdwqotfe9rCan5I1qkJzHabiEa+O+rLWMM7GfhQAv7GNgNeEuQPMl4ow/3qxRpwIARmY0+LBC6b71k4SngYYG7Y/jj8cKKQc7OA+iGGKnt2yq1NvzBRn+NZayBj1n4hIX926DD4NxJBYjcizjw8yLu3yL1IK5iC95irIC1g/yTgOcBGdxxHQNF6BO4z8CNEdxynPDsYDLUkghSa8OfaTF7wBQPplr4aA66YqDsDD6xeQQwaujNQ4zE9i0gHnjZ5JQowjoPbrUwfyncOhAO9Vi8wc6yIQkw+I+41JIf5Yz+cxl4jwFKzttHyZNQg28xQlh3Kni5hB0VeETgZ8D8bqFYCyIMi8FZiyxIvP5Mi78HnOTBGVnYveK8/YA3UKNXMgycDpIFk3H28aSFHwrM6RaiHot3DMQyDGGRDKfXv8ZyqAffycK+ofvDInExvFZuFJsiQ2zBZsELnL38Gfh2t/C74ToNZDhi/bmWHdvg+xmYhovzIpPE9fo2K7YAcQy2DVcdqsAvi/DfM4RVQ50km6Gq5yPYbiG6ynJ0BzzUBtNKEJcgNu4PUeNXbLFdGvBKEJchboNpHfDQVZaju4UIwc60Q2NPMlQhz0xLsAdckINTK4611USoUii2NTSqZsBP8oOfPAFnzBbCoQiJtokAiyz+ZKF6leXtGZifgw/0JnG+enzFMCjOttOdDH/ohaknC38fsMGaE2DggX9p2T8PC3zYsaBeX1GD0yAPfgVWhfDJE4T7t4UEZluM/0rLUXm4Hdix33l+NX4Fwyxc+Ymt7ZiFO660HDVZqC6yW2d7ZmuNf75lWhZ+FUEu3JDoKhTDnyGDF0IcQS4Lv5pvmba1JDBbY/xXWGa0w7wIbASx1vUVdTgJTORIYNth3hWWGVtDAtkKz9+dh+tCiKwmu4oUJMcCNgCvH7pPFBa8mZxA3kypc57lgHa4IwYvGkIdQaHYVhIkQlO1BAdPFe7d0hKp2RKRq1uIrrHsmofrLWSqavyKlKUFVcBCkIUb5ll2TbQps00nwEBTWz9kcnB/Dvbud20NmvAq0ncMQNTudIKHSzCxHSpv1ET3ugyZhTtGAri4A/YuQFWNX5Hm6lABqh2wdwYu6haiWW9gr/JGcf98S3cnXFdwg1pa51c0Aqp5pxd0f1pY8Hr5gGy2uQ0YDzvEsMTAKI37FY0UDSXjl2tiGP8UvAiwqeH7TRr0eJDZQlyGC9pguzAZXtHXVdEo0VDo2qm3i+GC2UI8fjPOXl4n9DmkHX5fdLKzxv0KGrBvKGpzSfEhxwu3byoUeo1XXwr2UkvGwHm2XqtTFIqhIwExnH+pJbN0E5t0zEaxvz9biDtgWifslXh/DX0UNGi7hFeEqAv26oITZwvxzI1aJWTwSKMFFkCuCksy8LaKxv6KJkiIMyAV+EcZxk+HsjjLt686ARaBJ4KNYGoHvD3Z3KDGr2j4hLgMcTu8PQtTRbAzB+W0Mlj1nQXebvBoFvYsuyYjTX4VTZEMZx0RnhgD754EkQw+AXqs8/67wSFtME6NX9FsuUAyXD9uBRwigh3YR2o2+sFTTLLfUV82RZORwCa2fcqr/n+mxcwW4mssY4EnBdpiLX8qmjASSpYrlwR2P054dqbFmEkbToFPtEM+WVCrxq9oukMg6RZts3A4wCQcAeIkUTgqUs+vaH4SABydECAWcJdTAM+IY4dVEiiaNQwyjgSFCN4xVVhpkkx4YruL/TX8UTT1CRC5MCjvwQfXV4FimCx665CitZLhAxwBXAvEvpVk1YS+PopmX6dScV++z1pE5ll2ysBSD0ZEjh0aAima+kIOz4VCr1RgvO/BHr4av6J1TgCJwfowQmB3Y2BCJrmdQ18eRavcRJNxX04wwB7q9hWteLexhT2NwNu09UFB6+0QQuCtxsJOsVq/ovXyAICxRmBkcmepckDRKjnAAAFGGaAr6X1QAihaKf7HQqcBApV/Fa3GgcTpZ5UAipZdl2IhY9D2B0ULj0qq8Sto8Y3SCoUSQKFQAigUrYaGu/DCasmquRJRUQK8KeP3ZIOQoWh8QSpCCbDF8AQKvUKsjdtN4fmjKrSPsnU9BRqCAHHkppgfWezxk+PzBDmroRCNq0AZHwrrhPdMqfDFOSVCC2KUAK/rLSox3PDtLKtXCvm8I4WicWOfakU46NQKngEb1a8RzW8E79/hwV09GR6/16drpCWOwOjq3oaE8aF3jfChz4Ts9d6I3jq/l37aj0tPoK8IC88OyGQscayVoIb2/CF0jLIc/vXQhT6iOsBmEcWQN3DH5QHLlnjk2sFqAty43t+DQr9w0OdDdnlbTCmuX+yfegJYC4GBF1cLt5wXkMtZjfsbvOpTKcH2/xbzsTNCShaMqBK8+dg/hpzALRcEvPBPQyanoU+je/9SSTj0zJAd3mIJU+D9U0sAG0POwPLlwh2XBOTz6v0b2vsbKBXgreMiPnxKSCEGY7QX6HXDn4zAwnOz9K4W/ECl34YPf0Lh8G+GdOUhSkHym1oCxBG0efDEox73zc/Q3mGJqmpEjRz6FPuEPSZW+WB3hb44XSVsk9YekRtnBYRFQXw1Ippg9vDIWSGBl748zqTN+7d78Je7PP7ymwztXZZYvX9De//+dcLeH6+wz8FVCikUMFNFACMQxnDjrKzuqmsCxDEEOcsRs8LUXj5hUtXwZuD+BT6P3+vT1qGVn0ZveSj0ChNPqDDuPRHFlLavmDS1PPQW4aZzsmQCrfnT4C0PUQU6R1kO/0aZSoqqPqkkwID3v/MXAcuXeGTzVlseGhjeQMvDF0J22cWmouUhtQSwyXaiF17e0PJgNfRp6Jp/WILtx8ZMOSOklCLRK5UEiBPV95YLAl541hBoy0NTtDxMOTNkh+1sKjo+U0uA9S0Pywx3XhKQb7dE6v0bvuVh5/ERB59SoRCnf/Wan4aOz4XfC+hdI3SOSur+LVT+rPdpN5Te2Zik5eFbZTrbLH1RusOfuhJgYM73rw953D0nQ67NEhZbzPAtrs+pTt4a3IDKUBl/f6+w5/4R+x9TpT9ujKk9v65bASzcflFArhPyXa1T948jCLJgMrB2Re1vZjA+hAWXf43a0Q6JQCUGgiIcNbtExkAlaoyDXK629RPorIX+1dIy873WJjPOXZZXVhiuODPLI7/1a6Z7iDiv3LdWGDUmZuoPyrz7I1WqQ7CVwVr3u9u7bENdN+rXO/4csZ1tmUvZPCAPPLTYY+6Xczz3V4+2ztqseDGeE6f6eoX3HlFhxoUlxrzVUhzClMuSrlbnhhiKr7aA/cdVyGegVITLZma5+YdZRCA/ogZhnzhhqn+tkB9l+cx5RQ49tUIErKsOfZwuortBm/oFe7MahwiMyMDSBz0uPy3HM3/26Oh0VxIOt/Ebzz3GurXChElVTrq4xDvGx/QmMYqnreboSzBMiKrQ5kNs4brvB9xwTpZKUegaZYkqw98a6flQ7BW8wHLsOWWOPKuMZ+CVqhq+EmCYxT0LdPnwjycNc76U47E7fNo7LG2difHXoLy5bq2w694RJ11c4l37RfRZt11PjV8JMHxeP4Ks55Ldmy/NcO3Xc/SvFrpGOoV7uEMez4dyvxDFcNgZZT51dpl8foPXNzpfoQQYrvKmjaHLg5XPCfO+kuOB6zPk85b8yOGfaRbjco11a4Ux74yZ/uMS7/tolQJQiNTrKwGGWdTyPch5sLjHZ/7Xcrz8nFm/w3S4RzqN7xZOhSVh8oyQqeeVGbWdXV/h0R2qSoDhFbV8WLtauOy/siy6PCDIWjpq4fU3ErU+f36JA4+rEAL96vWVAMPt9T3PGf+fb/OZ++Uszz/l0TnCiVrD7vU3I2r1Ri4cUq+vBBjW8ma7D8UiXP7tLLf8KIsRXKJbrbGodX6RQ7+wQdRSr68EGFZRywiM8GHJA07U+ttfPDq67Hpi1EzUmlzl5ItK7KqilhKglqJWFMM13wv49TlZorLUxutvJGodd06ZI1TUUgLUStQC5/X/9rjh8tNyLFnkRK1MZ23Km6iopQSol9fP+k7U+s1PM1z7jRyFNXUStb5W5lPfUVFLCVBLUcuHFf8U5p2e4083JqLWiNqUN8VsELVm/LjEe1XUUgLUqryZ8SDw4K5rMlx5ZpY1KwaJWlFtRK3yIFFrtIpaSoBaiVqdPqx+WfjZmVnunhcQ5CztNRa1Ro6J+dz5JSYlolafen0lQK1ErT/d6jPv9BwrnjZ1EbX+4xMVZlxYZqedYxW1lADDv480ipyoVSjAZd/M8rsfZ/FM7UWttpGWk/+nxJQvhsSoqKUEqKGo9dgfPOacluPvj9RH1Bp3QJWTf1LinRNU1FICUENRK4Krzs1y4/cC4rDGotY6wctZjj27xBFnhfieilpKgBqKWk8vMcw5LcfSu52oZTpqLGrtE3HyxSUmvN+JWiUVtZQAw+31c35y99jFAT3fylJcW1tRq9QvxBYOO7PMsd8p09aWeH0v/esDlQBNIGo9v8ww9/Qsf15YQ1Fr0KTWTru5Sa33fkRFLSVAjeZzg0TUuvMqJ2qtXVV7USssCR86KeSE88qMGq2ilhKgFqJWDJ0evPyicMWZWe65wl28UUtRq3etMHpMzOd/UGLSsRXK6KSWEoAaiVoe/PFmn1+enmPl3xJRK66tqPW+IytMv7DEmLE6qaUEqKGo1d8Hl34zx20XBXi+rcuk1innF/moTmopAWomahlX3nz0PjeptexRj84ut/a65pNaF5fYdZyKWkqAGpU38z5UqnDld7Pc9L2AuKqTWoomJ8CAqNXlw9OPuUmtJ+716ei0SK4Ok1o/KfGu9+uklhKgxusHF14ScO1ZWcq9G0QtW4ONywOTWh8/o8yxZ5dpy8MrFfc9Eb3lspG2g/uN5vk7PVj5T2Hu6TkevDFDvt3S1lWbkEcECq8IY8ZFTL+wxPsOjigAIRBk1Ji3yqHpCbDlxh8YuPs6n19+NcfalbUTtQaMv1qBfY+suPWDY2Oef0nWe33F1pWt20fbur5+db0j7M3eKPnwXR7nHNROLmcJctTE629cbh05xhJXICxrXX9bwsjCOmHvw6qcNq/oLtM2egK8rvetxHD9zBwZn/oYf1Lvf2m5u9VRvf62n6Yf/lKIJ+50Fw2BNu/9Ozy48zqfJ+9z+zfrYvwJMlk14G3tkepdIxz02ZB37RvRG9X3JPXTrvB6Ar1FYeHZWTKBJbatfbN7Y7t+dzF35yjL4WeFLvSp80lq0l7yzBu447IMy5d65PIbNABF48HzoNAvHHRqyM67xJTi+sX+qSeAta7q88LLwi3nu27OOFIjauS4PyzBDmNjpnw1pBSnYxDIpLnsmTNwyw8DXnzWEOQ0/GhoAnhQKglT/jNkh+0slTgdhQSTVuPPGli2TLjzpwH5dqfyKhrU+I1Tz3eeEHHQZ0IKcXpKyCat4U9GYOF3s/SuEbzM8N+rqxjmMnYFPvHNMp1tEFnqV/dMOwHiCNo8ePwRj/uvzJDvtMM+yKIYXtGr2CeM+2CVicdU6U+R908lAQYcw69nBYRl0Y0JNP6wEsARs8oEJn15nEljy8Nf7vB55LcZ2ju18tPoolf/OmGfwyrs/aGI/ojUtY+Y1JXKIuf9kfTEiYqtdP5VCNosR8wK00vSVLU8GLi3J8OT9/u0daj3b2R4PvT3CftPrbDnuyOKUTqbB01aqj6ewLoCLDwnIBNYrfnTBC0Poy2Hf71Mxaa3edCkZbA9b+D2ywL++bi2PDRFu3NBOPjUkJ13tqloeUgtAQYGXV54SbhVWx6ao+Zfgh3emrQ82HTvPq37U4st5ARu/mHAi88ZMtry0PDef6DlYfvRljBO9+yESUO/z7J/mPUtD+r9G7vlodQPu0yIOPhk1/LgGd0K8YYdnwvPDehbK3SOSlRfLX82pvc3UKkIh38rpKPNXfBnlACvL3o99qDH3XMDsjlLWFAjauTQp69XGH9AlYmfrKSu5SF1BBCBKIY7L8nQPtqS71Lv3+jJb64ER80ukzFQiRrjrazrVghroX+N4Pma+DZLCJTvtMS6GW7LvcaI0VY7nZtD+3LLiG1jbcyo+1B8Va1fVx22MgF0v45Cm+EUCiWAQqEEUCiUAApFLQmgjceKVkVsLFS0EKOgNXWLigFCJYCiFQkgUDbAuoQNKkkpaJFNLTZx+usMsMY4NigBFK3i/a1xRFhtgOeMbh5UtNiursTpP2+AZeZVO7wUiubnQOL0lxvgSbV8RYtubHzSGFhScceBimKKVskBTOg+/9WU4ckqvGJAtBKkaIUKkAGJ4JUQnjLTYQXwfxmtBClapAKU2Poz02CFQbACDyV3UGhbhKLZT4A4sfUHRFwyjIVF8avX8ysUTXsIxM7QF0OS+ArcX4CiB56WQxXNHP974BWg4MN9AMZazPHCCuCBrIZBiuZGnHUO/k/dwiprMWZxcgpYuMFTQUzR/AKYWPgVwGIcAeIkFrqpHwoaBima1fg98AvQn4GbEgLEZrYQ91i844RnLdyWcz+sK2oVzYYoWTz++27h+R6LN1uIzUZJwmWxOyK0GqRotgRYYvfxCzZxKynWIovBex7+NwfjyhCLC4cUikY3/igHpgiP7wT/PgkiERfmrz8BFoM3WagauDBwp4BC0TSNbxl3fcGFk4Xq4kGOXQb9lFjg59DWAUsD2LmyoXVaoWhUxBmQEJb1wYTPQlGc5b/6BECwC8B8TigA3826eEkPAkVjWz/YrHP0535OKMwCb8D4X9v6YJGZIIeB9xQ8nIPxJTc/qaeAoiH7fnIgJViyO+zzG4hmy6uFXrNRq5wdD7KvUDHwNdmw9VqhaEgOiItkztxXqIzfRHXzNZ69W4gSXeC2friuA7xYdQFF44U+UYfr+7l2qnBbj8Xrltfa8SZDm6VgZ1pMFr5ShJcDxxztEVI0jP0HIEV4uQJftRZZuplIZpMEmC3E40G6hVURfCHQFYqKxiOAieALM4RVC8BsHPu/4XLcbiFaZPE/LSzogzmd4MdQ1ddWkfLQp9oJfj9c/mlhwUyLv6nQZ9NVoNdeYicLHEmCCO7PwXv6ITKqECtSGve3g1eCRzyYCITHQCyy+UKOeYPri+xSsN1CETimAi8F4OnMgIIUljwD8CrwUhmO6RaKS8G+nvFv8QjkQAZ9peWALNwRucqQ3i+gSI3z95wxRv1w8HThns1VfbbqgoyBfOAE4Z4inJgBI6611Oprr0jBolvrgynA1OnCPYveIO7fqhtiJgvVRRb/ROHaEpyUBc8oCRR1bnMwrtXB64eTpgnXLbL4k2XLizVvuu9/4AGusMzIw5wq2EjbJRR1iPk9EN+1Osw4QZj3Zo1/q9egDDzQ1ZbuAObHEIRaHVLUsNoTuAgkLMLUqULP1hj/Nu0BGnjA+ZZJOejxYfsCVCUFl28rmtrzV/PgV+CFMnxqqrB4a41/m6o4AznBVGFxL0yswIOd4FvXN6RlUsWQO34LUSf4VXiwD/bfVuPf5jLmZKHaY/FOEp5eCgcW4Od58HwwVlVjxRB6fR9M3jW3/XwJHHiS8HSPdVOMbONdYduMmXZDr8W1lmMM/CgLY/oda3X1umKrE10B2sGUYUUMXzlWWLCxzdWdAIPbJrqFaK5lxzyc68EMAxRcgiwqnCm2NNyJweYTwTWCuQX4+gxhVY/Fe6P2hroQgI1UY4CrLR/OwOwA9qsAJYgERE8ExeY8vgWbAy8DlOEPVZh1vHD7xrbFEF6XOvR/yKDTAIu5FqYZ+FoA4yNHhJgN2oHuIGpxJTcpmkgOjAeEsDSGHxwL8xDsUHv9YSfApk6DCy3Zf4HjBU7NwL4GKLrjLUqehBElQ0sZvQU88NoSBlTgIYFLVsLVpwvl4fL6NSPApoiARXpgCjA9ho+2QUfsjjsiV0K14qpIooRorn6dpItYPPCySUJYhD4DvwPmdcMtAxsbhtvwa0qAQYZvBv9R11h28eFjMRwRw/vboMM4T0A1WVCavGjWdWe7FXfJE1dypM+rkxg6g94z4+HU0Uzi6ROjf8DAjQK//aSw/FXOEmKkNj1mdTGiJKazMqiM1WPZCdgvhgMtfMDCLgZGB2wYSB5gwsBn7cIjLfdurS/xDXweuHw9dO/XaoFlAn8wcHcB/jhdeH6wPYDrOq7Hc68bZlrMJDCLId64pnu95V9DeAcwQWD3yH09VqDTQgfQJpBDWy/qjaqFEm7jWp+FXuBZD56x8BSwJIBnjhZWbul7X0v8P0NHdeQTph+vAAAAAElFTkSuQmCC'

# The real ZYNK wordmark (assets/wordmark.svg on the site), path data unchanged. Never redrawn.
WORDMARK = ('<svg class="zk-logo" viewBox="0 0 296 64" role="img" aria-label="ZYNK" focusable="false"><g fill="currentColor">'
            '<path d="M14 12 L72 12 L66 23 L56 23 L30 41 L72 41 L66 52 L8 52 L14 41 L40 23 L8 23 Z"/>'
            '<path d="M82 12H99L114 31L129 12H146L122 41V52H106V41L82 12Z"/>'
            '<path d="M156 12H172L198 37V12H214V52H198L172 27V52H156V12Z"/>'
            '<path d="M228 12H244V29L266 12H286L258 32L288 52H267L244 36V52H228V12Z"/></g></svg>')
ICON_CHECK = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M3.5 8.5l3 3 6-6.5"/></svg>'
ICON_BANG = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M8 3.5v5.5M8 11.8v.7"/></svg>'
ICON_ARROW = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M5 11l6-6M6 5h5v5"/></svg>'

# kind -> (title, what happened, what to do). The first line of "what to do" is a numbered list when it has several.
ERRORS = {
    'no_gpu': ('No GPU on this session', 'Colab is running on a plain processor, so there is nothing to speed up.',
               ['Open Runtime, then Change runtime type.', 'Pick T4 GPU and press Save.', 'Press play on this cell again.']),
    'damaged': ('The download was damaged', 'Nothing was installed. ZYNK Studio only runs files it has checked.',
                ['Run the cell again.', 'If it keeps happening, check your connection.']),
    'outdated': ('This notebook is out of date', 'A newer ZYNK Studio is out and this copy does not match it.',
                 ['Open the newest notebook from the ZYNK upscaler page and press play there.']),
    'link': ('The private link could not open', 'Your GPU is fine. Only the link to it did not start.',
             ['Run the cell again.']),
    'link_lost': ('The private link stopped', 'Your GPU session is fine, but the link to it closed.', ['Run the cell again.']),
    'worker_lost': ('ZYNK Studio stopped', 'The worker on this GPU ended, so files from this session are gone.', ['Run the cell again.']),
    'start': ('ZYNK Studio did not start', 'The worker did not answer in time.', ['Run the cell again.']),
    'site': ('That site address is not allowed', 'ZYNK_SITE must be https://zynk4k.vercel.app. Nothing was started.',
             ['Remove ZYNK_SITE, or set it to https://zynk4k.vercel.app.', 'Press play again.']),
    'topaz': ('Topaz engine was not installed', 'The Topaz .deb could not be read from this session or the link.',
              ['Upload TopazVideoAIBeta_*.deb into Colab (Files panel -> /content) or mount your Google Drive and put it in MyDrive.',
               'Or paste a direct download link in the Topaz .deb field, then run the cell again.']),
    'access': ('Access code required', 'This Colab needs your current ZYNK code before it starts.',
               ['Open https://zynk4k.vercel.app (or /codes), sign in with Discord and press Copy — the code changes every 15 minutes.',
                'Or run !code in the ZYNK Discord server.',
                'Paste it into the Access Code field and press play again.']),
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
        self.note: str = ''  # live line under "Preparing your GPU…" (download %, install)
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
            lines += [f'Connect to ZYNK: {self.link}', KEEP_OPEN]
        return lines


CSS = '''
.zk { box-sizing: border-box; width: 100%; max-width: 640px; margin: 4px 0; padding: 12px; background: #eef1ec; color: #1c241a;
  border: 1px solid #dfe3dc; border-radius: 14px;
  font: 15px/1.45 "Archivo", "Segoe UI Variable Display", "Segoe UI", system-ui, -apple-system, Roboto, Arial, sans-serif; }
.zk *, .zk *::before, .zk *::after { box-sizing: border-box; }
.zk p, .zk h2, .zk ol { margin: 0; padding: 0; }
.zk-top { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding: 4px 6px 14px; }
.zk-logo-img { display:block; width:28px; height:28px; border-radius:7px; }
.zk-brand { font-size:18px; font-weight:800; letter-spacing:.02em; color:#1b2219; }
.zk-tag { display:inline-flex; align-items:center; height:22px; padding:0 8px; border-radius:5px; background:#3f8f24; color:#ffffff;
  font-size:10.5px; font-weight:800; letter-spacing:.1em; }
.zk-chip { margin-left: auto; display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border: 1px solid #dfe3dc;
  background:#f4f6f2; border-radius: 6px; font-size: 13px; font-weight: 700; color: #1c241a; white-space: nowrap; }
.zk-chip i { width: 7px; height: 7px; border-radius: 50%; background: #49a02b; }
.zk-panel { padding: 20px; background: #ffffff; border: 1px solid #dfe3dc; border-radius: 10px; box-shadow: 0 1px 2px rgba(28,36,26,.04); }
.zk-title { font-size: 26px; line-height: 1.15; font-weight: 800; letter-spacing: -.015em; color: #1c241a; }
.zk-sub { margin-top: 6px; font-size: 14px; color: #667164; }
.zk-bar { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin: 16px 0 6px; }
.zk-bar span { height: 5px; border-radius: 999px; background: #dfe3dc; }
.zk-bar span[data-state="done"] { background: #3f8f24; }
.zk-bar span[data-state="active"] { background: #6da54f; animation: zk-fade 1.6s ease-in-out infinite; }
.zk-bar span[data-state="failed"] { background: #a66a12; }
.zk-steps { list-style: none; }
.zk-step { display: flex; flex-wrap: wrap; align-items: center; gap: 2px 12px; padding: 11px 0; border-bottom: 1px solid #e9ece7; }
.zk-step:last-child { border-bottom: 0; }
.zk-mark { position: relative; flex: none; width: 22px; height: 22px; border-radius: 50%; border: 2px solid #cdd4c8; display: grid; place-items: center; }
.zk-mark svg { width: 14px; height: 14px; fill: none; stroke: #ffffff; stroke-width: 2.2; stroke-linecap: round; stroke-linejoin: round; }
.zk-step[data-state="done"] .zk-mark { background: #3f8f24; border-color: #3f8f24; }
.zk-step[data-state="active"] .zk-mark { border-color: #3f8f24; animation: zk-pulse 1.6s ease-out infinite; }
.zk-step[data-state="active"] .zk-mark::after { content: ""; width: 8px; height: 8px; border-radius: 50%; background: #3f8f24; }
.zk-step[data-state="failed"] .zk-mark { background: #a66a12; border-color: #a66a12; }
.zk-label { flex: 1 1 0; min-width: 0; font-weight: 700; color: #1c241a; }
.zk-step[data-state="pending"] .zk-label { color: #8d968a; font-weight: 600; }
.zk-detail { flex: none; font-size: 13px; color: #667164; font-variant-numeric: tabular-nums; }
.zk-step[data-state="pending"] .zk-detail { display: none; }
.zk-live { margin-top: 14px; }
.zk-liverow { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 700; color: #1c241a; }
.zk-dot { flex: none; width: 8px; height: 8px; border-radius: 50%; background: #cdd4c8; }
.zk-dot[data-on="1"] { background: #49a02b; animation: zk-pulse 1.6s ease-out infinite; }
.zk-stats { margin-top: 2px; padding-left: 16px; font-size: 13px; color: #667164; font-variant-numeric: tabular-nums; }
.zk-rule { height: 1px; margin: 6px 0 18px; background: #dfe3dc; border: 0; }
.zk-go { display: flex; align-items: center; justify-content: center; gap: 8px; width: 100%; min-height: 48px; padding: 0 24px; border-radius: 8px;
  background: #3f8f24; color: #ffffff; font-size: 16px; font-weight: 800; text-decoration: none; transition: background .15s ease;
  box-shadow: 0 1px 2px rgba(63,143,36,.25); }
.zk a.zk-go, .zk a.zk-go:visited, .zk a.zk-go:hover { color: #ffffff !important; text-decoration: none; }
.zk-go:hover { background: #49a02b; }
.zk-go:focus-visible { outline: 2px solid #6da54f; outline-offset: 3px; }
.zk-go svg { width: 18px; height: 18px; fill: none; stroke: #ffffff; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.zk-keep { margin-top: 14px; font-size: 14px; font-weight: 600; color: #1c241a; }
.zk-quiet { margin-top: 4px; font-size: 13px; color: #8d968a; }
.zk-todo { margin-top: 14px; padding-left: 0; list-style-position: inside; font-size: 14px; color: #1c241a; }
.zk-todo li { margin: 3px 0; padding-left: 2px; }
.zk-todo li::marker { color: #8d968a; font-weight: 700; }
.zk-why { margin-top: 6px; font-size: 14px; color: #667164; }
.zk-lost { margin-top: 14px; }
@keyframes zk-pulse { 0% { box-shadow: 0 0 0 0 rgba(73,160,43,.35); } 70%, 100% { box-shadow: 0 0 0 7px rgba(73,160,43,0); } }
@keyframes zk-fade { 0%, 100% { opacity: .45; } 50% { opacity: 1; } }
@media (max-width: 440px) {
  .zk { padding: 8px; border-radius: 12px; }
  .zk-panel { padding: 16px; border-radius: 8px; }
  .zk-title { font-size: 22px; }
  .zk-chip { margin-left: 0; }
  .zk-detail { flex-basis: 100%; padding-left: 34px; }
  .zk-go { font-size: 16px; }
}
@media (prefers-reduced-motion: reduce) {
  .zk *, .zk *::before, .zk *::after { animation: none; transition: none; }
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
    return (f'<li class="zk-step" data-state="{state}"><span class="zk-mark">{mark}</span>'
            f'<span class="zk-label">{_e(STEPS[i])}</span><span class="zk-detail">{detail}</span></li>')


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
    return (f'<div class="zk-live"><p class="zk-liverow"><i class="zk-dot"{" data-on=" + chr(34) + "1" + chr(34) if on else ""}></i>'
            f'<span>{"Connected to ZYNK" if on else "Waiting for ZYNK to connect"}</span></p>'
            f'<p class="zk-stats">{counts}{mem_text}</p></div>')


def render(card: Card) -> str:
    """The whole card as one HTML string. Everything that varies is escaped."""
    chip = ''
    if card.gpu and not card.stopped:
        name, gb = card.gpu
        chip = f'<span class="zk-chip"><i></i>{_e(name)}{", " + str(int(gb)) + " GB" if gb else ""}</span>'
    if card.stopped:
        head = '<h2 class="zk-title">Stopped</h2><p class="zk-sub">Press play to start again.</p>'
    elif card.error:
        title, why, todo = ERRORS.get(card.error[0], DEFAULT_ERROR)
        if card.error[0] not in ERRORS:
            why = card.error[1]
        head = f'<h2 class="zk-title">{_e(title)}</h2><p class="zk-sub">{_e(why)}</p>'
    elif card.ready:
        head = f'<h2 class="zk-title">Your GPU is ready</h2><p class="zk-sub">Ready in {fmt_s(card.elapsed())}.</p>'
    else:
        sub = _e(card.note) if card.note else 'About a minute.'
        head = f'<h2 class="zk-title">Preparing your GPU…</h2><p class="zk-sub">{sub}</p>'
    bar = ''.join(f'<span data-state="{s}"></span>' for s in card.state)
    steps = ''.join(_step(i, card) for i in range(4))
    if card.stopped:
        tail = ''
    elif card.error:
        _, _, todo = ERRORS.get(card.error[0], DEFAULT_ERROR)
        items = ''.join(f'<li>{_e(t)}</li>' for t in todo)
        tail = f'<hr class="zk-rule"><ol class="zk-todo">{items}</ol>'
        if card.error[0] == 'outdated':
            tail += (f'<a class="zk-go zk-lost" href="{_e(card.site)}/upscaler" target="_blank" rel="noopener noreferrer">'
                     f'Open the newest notebook{ICON_ARROW}</a>')
    elif card.ready:
        tail = (f'<hr class="zk-rule"><a class="zk-go" href="{_e(card.link)}" target="_blank" rel="noopener noreferrer">'
                f'Connect to ZYNK{ICON_ARROW}</a><p class="zk-keep">{_e(KEEP_OPEN)}</p>')
    else:
        tail = ''
    body = '' if card.stopped else f'<div class="zk-bar">{bar}</div><ol class="zk-steps">{steps}</ol>{tail}'
    return (f'<div class="zk" role="status" aria-live="polite"><style>{CSS}</style>'
            f'<div class="zk-top"><img class="zk-logo-img" src="{ZYNK_PNG}" alt="ZYNK" />'
            f'<span class="zk-brand">ZYNK</span><span class="zk-tag">GPU</span>{chip}</div>'
            f'<div class="zk-panel">{head}{body}</div></div>')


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
    """Ends the worker and every tunnel. Never raises: it runs when the person presses Stop."""
    for key in list(PROCS):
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
        PROCS[key] = None


def watch(card: Card, screen, token: str, port: int = PORT) -> None:
    """Keeps the cell alive after Ready: every few seconds it rewrites the same card with what the worker says. If the
    worker dies, or every tunnel dies, it shows that card; if the cell is interrupted it stops all and shows Stopped."""
    try:
        while True:
            worker = PROCS.get('worker')
            if worker is not None and worker.poll() is not None:
                card.state[2] = 'failed'  # the worker is the step that stopped
                card.fail('worker_lost', ERRORS['worker_lost'][1])
                stop_all()
                screen.update(card)
                return
            tunnels = [PROCS.get(k) for k in ('tunnel', 'serveo', 'pinggy') if PROCS.get(k) is not None]
            if tunnels and all(p.poll() is not None for p in tunnels):
                card.state[3] = 'failed'
                card.link = None
                card.fail('link_lost', ERRORS['link_lost'][1])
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
    """ZYNK_DEV_BENCH=1: runs zynk_studio.bench from the checked bundle and prints what it says as it says it."""
    env = {k: v for k, v in os.environ.items() if k != 'ZYNK_STUDIO_TOKEN'}
    p = subprocess.Popen([sys.executable, '-u', '-m', 'zynk_studio.bench'], cwd=str(app), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='', flush=True)
    return p.wait()


def main(site: str | None = None, bundle_url: str = '', bundle_sha256: str = '', bundle_version: str = '',
         access_code: str = '', topaz_deb: str = '', screen=None, clock=time.monotonic) -> None:
    screen = screen or Screen()
    site = site or os.environ.get('ZYNK_SITE') or DEFAULT_SITE  # test-only override; the notebook form has no field for it
    card = Card(site if site in ALLOWED_SITES else DEFAULT_SITE, clock)
    try:
        card.site = clean_site(site)
    except BootError as e:
        card.fail(e.kind, str(e))
        screen.update(card)
        return
    key = None
    if not os.environ.get('ZYNK_SKIP_ACCESS') == '1':
        try:
            key = verify_access(access_code, card.site)
        except BootError as e:
            card.fail(e.kind, str(e))
            screen.update(card)
            return
    else:  # developer bypass: the key comes from the environment (never from the notebook)
        dev = os.environ.get('ZYNK_CODE_KEY', '').strip().lower()
        key = bytes.fromhex(dev) if len(dev) == 64 else None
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
        app = install(bundle_url, ROOT, bundle_sha256, bundle_version, key)
        card.finish(1)
        if os.environ.get('ZYNK_DEV_BENCH') == '1':  # developer entry: the T4 proof replaces the worker (the same checked bundle)
            screen.update(card)
            install_requirements(app)
            run_bench(app)
            return
        card.begin(2)
        card.note = 'Installing the worker parts…'
        screen.update(card)
        install_requirements(app)
        install_onnx_runtime(card, screen)
        token = secrets.token_urlsafe(32)
        start(app, token, install=False)
        wait_up(token)
        card.note = ''
        card.finish(2)
        card.begin(3)
        screen.update(card)
        card.link = connect_link(card.site, tunnels(), token)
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
