"""Sealed blobs for ZYNK: ChaCha20-Poly1305 AEAD (RFC 8439), pure standard library.

Used by the notebook builders and worker/pack.py to seal the hidden notebook payload and the worker bundle. The
32-byte key is NOT stored in the notebook or in the bundle: it lives in the Vercel env var ZYNK_CODE_KEY (and in
sites/zynk/.env.local for local builds) and is only returned by POST /api/access/redeem for a currently valid code.

Blob layout (Z2): b'Z2' | nonce (12) | ciphertext | tag (16)
  key        = 32 bytes; nonce = 12 random bytes (never reused)
  ciphertext = ChaCha20(key, counter=1, nonce, plaintext)
  tag        = Poly1305(ChaCha20 block(key, counter=0, nonce)[:32], AAD | pad | ct | pad | lengths)
  AAD        = b'z2'
The same construction is inlined in colab/bootstrap.py and colab/sealed_notebook.py so the runtime needs nothing
beyond the Python standard library.

Legacy Z1 blobs (b'Z1' | nonce(16) | ciphertext | tag(32), SHA-256 keystream + HMAC-SHA256) are still opened for
old worker bundles / old notebooks; new builds always seal as Z2.
"""
import hashlib
import hmac
import os
import secrets
import struct
from pathlib import Path

MAGIC = b'Z2'
LEGACY_MAGIC = b'Z1'
NONCE = 12
TAG = 16
LEGACY_NONCE = 16
LEGACY_TAG = 32
KEY_BYTES = 32
ENV_NAME = 'ZYNK_CODE_KEY'
_AAD = b'z2'
_MASK = 0xffffffff
_P = (1 << 130) - 5


def parse_key(text: str) -> bytes:
    hex_text = (text or '').strip().lower()
    if len(hex_text) != 64 or any(c not in '0123456789abcdef' for c in hex_text):
        raise ValueError(f'{ENV_NAME} must be 64 hex characters (32 bytes).')
    return bytes.fromhex(hex_text)


def load_key(site_dir: Path | None = None) -> bytes:
    """Reads ZYNK_CODE_KEY from the environment, or from sites/zynk/.env.local (local builds only; never deployed)."""
    raw = os.environ.get(ENV_NAME)
    if not raw:
        site = Path(site_dir) if site_dir else Path(__file__).resolve().parent.parent
        env_file = site / '.env.local'
        if env_file.exists():
            for line in env_file.read_text(encoding='utf-8').splitlines():
                if line.strip().startswith(ENV_NAME + '='):
                    raw = line.split('=', 1)[1].strip()
                    break
    if not raw:
        raise SystemExit(f'{ENV_NAME} is missing: set it in the environment or in sites/zynk/.env.local')
    return parse_key(raw)


# --- ChaCha20 (RFC 8439) ------------------------------------------------------------------------------------------
def _rotl(v: int, n: int) -> int:
    return ((v << n) | (v >> (32 - n))) & _MASK


def _quarter(s: list[int], a: int, b: int, c: int, d: int) -> None:
    s[a] = (s[a] + s[b]) & _MASK
    s[d] = _rotl(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & _MASK
    s[b] = _rotl(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b]) & _MASK
    s[d] = _rotl(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & _MASK
    s[b] = _rotl(s[b] ^ s[c], 7)


def _chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    k = struct.unpack('<8I', key)
    n = struct.unpack('<3I', nonce)
    initial = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574, *k, counter & _MASK, *n]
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
    return struct.pack('<16I', *(((s[i] + initial[i]) & _MASK) for i in range(16)))


def _chacha20_xor(key: bytes, counter: int, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    for offset in range(0, len(data), 64):
        stream = _chacha20_block(key, counter + offset // 64, nonce)
        chunk = data[offset:offset + 64]
        out[offset:offset + len(chunk)] = bytes(a ^ b for a, b in zip(chunk, stream))
    return bytes(out)


def _poly1305(key: bytes, msg: bytes) -> bytes:
    r = int.from_bytes(key[:16], 'little') & 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(key[16:32], 'little')
    acc = 0
    for i in range(0, len(msg), 16):
        block = msg[i:i + 16]
        num = int.from_bytes(block + b'\x01', 'little')
        acc = ((acc + num) * r) % _P
    return ((acc + s) & ((1 << 128) - 1)).to_bytes(16, 'little')


def _pad16(data: bytes) -> bytes:
    rem = len(data) % 16
    return data if rem == 0 else data + b'\x00' * (16 - rem)


def _aead_tag(key: bytes, nonce: bytes, ciphertext: bytes, aad: bytes = _AAD) -> bytes:
    otk = _chacha20_block(key, 0, nonce)[:32]
    mac_data = _pad16(aad) + _pad16(ciphertext) + struct.pack('<QQ', len(aad), len(ciphertext))
    return _poly1305(otk, mac_data)


def seal(data: bytes, key: bytes, nonce: bytes | None = None, aad: bytes = _AAD) -> bytes:
    if len(key) != KEY_BYTES:
        raise ValueError('seal key must be 32 bytes')
    nonce = nonce if nonce is not None else secrets.token_bytes(NONCE)
    if len(nonce) != NONCE:
        raise ValueError('nonce must be 12 bytes')
    ct = _chacha20_xor(key, 1, nonce, data)
    tag = _aead_tag(key, nonce, ct, aad)
    return MAGIC + nonce + ct + tag


def _open_z2(blob: bytes, key: bytes) -> bytes:
    if len(blob) < len(MAGIC) + NONCE + TAG:
        raise ValueError('bad sealed blob')
    nonce = blob[len(MAGIC):len(MAGIC) + NONCE]
    ct = blob[len(MAGIC) + NONCE:-TAG]
    tag = blob[-TAG:]
    want = _aead_tag(key, nonce, ct)
    if not hmac.compare_digest(tag, want):
        raise ValueError('wrong key or damaged data')
    return _chacha20_xor(key, 1, nonce, ct)


# --- legacy Z1 (SHA-256 keystream + HMAC-SHA256) ------------------------------------------------------------------
def keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out += hashlib.sha256(key + nonce + counter.to_bytes(8, 'big')).digest()
        counter += 1
    return bytes(out[:length])


def seal_z1(data: bytes, key: bytes, nonce: bytes | None = None) -> bytes:
    if len(key) != KEY_BYTES:
        raise ValueError('seal key must be 32 bytes')
    nonce = nonce or secrets.token_bytes(LEGACY_NONCE)
    stream = keystream(key, nonce, len(data))
    ct = bytes(a ^ b for a, b in zip(data, stream))
    tag = hmac.new(key, b'z1' + nonce + ct, hashlib.sha256).digest()
    return LEGACY_MAGIC + nonce + ct + tag


def _open_z1(blob: bytes, key: bytes) -> bytes:
    if len(blob) < len(LEGACY_MAGIC) + LEGACY_NONCE + LEGACY_TAG or blob[:2] != LEGACY_MAGIC:
        raise ValueError('bad sealed blob')
    nonce = blob[2:2 + LEGACY_NONCE]
    ct = blob[2 + LEGACY_NONCE:-LEGACY_TAG]
    tag = blob[-LEGACY_TAG:]
    want = hmac.new(key, b'z1' + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, want):
        raise ValueError('wrong key or damaged data')
    stream = keystream(key, nonce, len(ct))
    return bytes(a ^ b for a, b in zip(ct, stream))


def open_sealed(blob: bytes, key: bytes) -> bytes:
    if len(key) != KEY_BYTES:
        raise ValueError('bad key')
    if blob[:2] == MAGIC:
        return _open_z2(blob, key)
    if blob[:2] == LEGACY_MAGIC:
        return _open_z1(blob, key)
    raise ValueError('bad sealed blob')
