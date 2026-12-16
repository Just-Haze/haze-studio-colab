"""Packs the worker into the sealed bundle the Colab notebook installs.

    python worker/pack.py                 # -> worker/dist/zynk-studio-<version>.bin + latest.json
    python worker/pack.py --base https://example.com/worker

The zip inside is encrypted (colab/seal.py: ChaCha20-Poly1305 AEAD, RFC 8439) with ZYNK_CODE_KEY — read from the
environment or from sites/zynk/.env.local, the same key that lives in the Vercel env and is returned by
/api/access/redeem only for a currently valid access code. A plain zip is never written to dist/.

The notebook pins the version and the SHA-256 of the sealed .bin, so latest.json may only say *where* the bundle
lives, never which bundle to trust (see colab/bootstrap.py). Run this after any change under worker/zynk_studio/,
then rebuild the notebooks (colab/build_notebook.py and colab/build_notebook_final.py).
"""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE / 'zynk_studio'
DIST = HERE / 'dist'
DEFAULT_BASE = 'https://zynk4k.vercel.app/worker/dist'
# Fixed timestamp inside the zip so the same sources always produce the same SHA-256.
STAMP = (2026, 1, 1, 0, 0, 0)

sys.path.insert(0, str(HERE.parent / 'colab'))
import seal  # noqa: E402


def version() -> str:
    ns: dict = {}
    exec((PKG / '__init__.py').read_text(encoding='utf-8'), ns)  # VERSION = '...' only
    return ns['VERSION']


def sources() -> list[Path]:
    files = sorted(p for p in PKG.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in
                   ('.py', '.json', '.txt', '.md') and p.name != '.DS_Store')
    return files


def zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in sources():
            info = zipfile.ZipInfo(str(path.relative_to(HERE)).replace('\\', '/'), date_time=STAMP)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
        for extra, name in ((HERE / 'requirements.txt', 'requirements.txt'), (HERE / 'LICENSES.md', 'LICENSES.md')):
            info = zipfile.ZipInfo(name, date_time=STAMP)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, extra.read_bytes())
    return buf.getvalue()


def build(base: str) -> Path:
    ver = version()
    key = seal.load_key(HERE.parent)
    sealed = seal.seal(zip_bytes(), key)
    DIST.mkdir(parents=True, exist_ok=True)
    path = DIST / f'zynk-studio-{ver}.bin'
    path.write_bytes(sealed)
    manifest = {
        'version': ver,
        'url': f'{base.rstrip("/")}/{path.name}',
        'sha256': hashlib.sha256(sealed).hexdigest(),
        'bytes': len(sealed),
        'sealed': 'z2',
    }
    (DIST / 'latest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8', newline='\n')
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=DEFAULT_BASE)
    a = ap.parse_args()
    out = build(a.base)
    meta = json.loads((DIST / 'latest.json').read_text(encoding='utf-8'))
    print(f'{out.name}  {meta["bytes"]:,} bytes  {meta["sha256"]}')
    print(f'url  {meta["url"]}')
