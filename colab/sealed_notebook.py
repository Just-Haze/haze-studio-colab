"""Builds the sealed ZYNK Colab notebook (used by build_notebook.py and build_notebook_final.py).

Cell 1 takes the access code and checks it with the site. Cell 2 is only a small standard-library loader: it redeems
the code again to get the key from /api/access/redeem, opens the sealed payload (ChaCha20-Poly1305, RFC 8439; see
colab/seal.py) and exec()s it. The payload carries the worker bundle pin (sealed .bin URL + SHA-256) and
colab/bootstrap.py verbatim; neither the bootstrap source nor the pin is readable in the notebook, and without a
currently valid code there is no key.
"""
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
sys.path.insert(0, str(HERE))
import seal  # noqa: E402

BOOTSTRAP = HERE / 'bootstrap.py'
LATEST = SITE / 'worker' / 'dist' / 'latest.json'

INTRO = """\
**ارفع الفيديو إلى 2× بالنماذج المفكوكة (Proteus · Iris) وأضف إطارات وسلو موشن (Apollo · Chronos) — على GPU مجاني من Google.**

Upscale video 2× with the decrypted models (Proteus · Iris) and add frames or slow motion (Apollo · Chronos) — on a free Google GPU.

| 1. اختر GPU / Pick a GPU | 2. شغّل / Press play | 3. اتصل / Connect |
|:--|:--|:--|
| Runtime ← Change runtime type ← **T4 GPU** | زر التشغيل في الخلية تحت / the play button below | اضغط **Connect to ZYNK** / click it |

[افتح ZYNK / Open ZYNK](https://zynk4k.vercel.app/)

**مهم / Good to know**

- مجاني، بدون مفتاح وبدون حد أسبوعي. Free, no key and no weekly limit.
- الكود يتغيّر كل 15 دقيقة — انسخ الكود الحالي من موقع ZYNK قبل التشغيل. The code changes every 15 minutes — copy the current one from the ZYNK website before you start.
- أبقِ هذه الصفحة مفتوحة أثناء العمل. Keep this tab open while you work.
- ملفاتك تنتقل من متصفحك إلى هذه الجلسة فقط وتختفي عند نهايتها. Your files go to this session only and are gone when it ends.
- لا تشارك نسخة من هذا الدفتر فيها مخرجات. Do not share a copy saved with its output: the output holds your private link.
"""


def chunk(text: str, width: int = 92) -> list[str]:
    return [text[i:i + width] for i in range(0, len(text), width)]


def _payload(meta: dict, boot: str) -> str:
    return (
        'BUNDLE_URL = "' + meta['url'] + '"\n'
        'BUNDLE_VERSION = "' + meta['version'] + '"\n'
        'BUNDLE_SHA256 = "' + meta['sha256'] + '"\n'
        "\n" + boot + "\n"
        "main(bundle_url=BUNDLE_URL, bundle_version=BUNDLE_VERSION, bundle_sha256=BUNDLE_SHA256, access_code=ACCESS_CODE)\n"
    )


def build(name: str) -> dict:
    if not LATEST.exists():
        raise SystemExit('worker/dist/latest.json is missing: run `python worker/pack.py` first.')
    meta = json.loads(LATEST.read_text(encoding='utf-8'))
    if not str(meta.get('url', '')).endswith('.bin') or meta.get('sealed') not in ('z1', 'z2'):
        raise SystemExit('worker/dist/latest.json is not a sealed bundle: run `python worker/pack.py` first.')
    key = seal.load_key(SITE)
    boot = BOOTSTRAP.read_text(encoding='utf-8').rstrip() + '\n'
    blob = seal.seal(_payload(meta, boot).encode('utf-8'), key)
    b64 = base64.b64encode(blob).decode('ascii')
    lines = chunk(b64)
    quoted = '"\n    "'.join(lines)
    loader = (
        '#@title 2 · تشغيل ZYNK / Start ZYNK { display-mode: "form" }\n'
        '#@markdown اضغط التشغيل بعد نجاح التحقق في الخلية الأولى. / Press play after cell 1 accepts your code.\n'
        '\n'
        'import base64, hashlib, hmac, json, struct, urllib.request\n'
        'ZYNK_SITE = "https://zynk4k.vercel.app"\n'
        '_code = (globals().get("ACCESS_CODE") or "").strip().upper()\n'
        'if not (globals().get("ZYNK_UNLOCKED") is True and _code):\n'
        '    raise RuntimeError("شغّل الخلية الأولى وأدخل كوداً صحيحاً أولاً — الخلية الثانية مقفلة.")\n'
        'def _redeem(_c):\n'
        '    _r = urllib.request.Request(ZYNK_SITE + "/api/access/redeem", method="POST",\n'
        '        headers={"Content-Type": "application/json", "User-Agent": "zynk-studio-colab"},\n'
        '        data=json.dumps({"code": _c}).encode("utf-8"))\n'
        '    with urllib.request.urlopen(_r, timeout=30) as _x:\n'
        '        return json.loads(_x.read() or b"{}")\n'
        'try:\n'
        '    _d = _redeem(_code)\n'
        'except Exception:\n'
        '    _d = {}\n'
        '_h = str(_d.get("k") or "").strip().lower() if isinstance(_d, dict) else ""\n'
        'if not (_d.get("ok") is True and len(_h) == 64):\n'
        '    raise RuntimeError("انتهت صلاحية الكود — انسخ الكود الحالي من موقع ZYNK وأعد تشغيل الخلية الأولى. / '
        'Code expired: copy the current code from the ZYNK website and run cell 1 again.")\n'
        '_key = bytes.fromhex(_h)\n'
        '_q0 = (\n'
        '    "' + quoted + '"\n'
        ')\n'
        '_blob = base64.b64decode(_q0)\n'
        'def _rot(_v, _n):\n'
        '    return ((_v << _n) | (_v >> (32 - _n))) & 0xFFFFFFFF\n'
        'def _q(_s, _a, _b, _c, _d):\n'
        '    _s[_a] = (_s[_a] + _s[_b]) & 0xFFFFFFFF; _s[_d] = _rot(_s[_d] ^ _s[_a], 16)\n'
        '    _s[_c] = (_s[_c] + _s[_d]) & 0xFFFFFFFF; _s[_b] = _rot(_s[_b] ^ _s[_c], 12)\n'
        '    _s[_a] = (_s[_a] + _s[_b]) & 0xFFFFFFFF; _s[_d] = _rot(_s[_d] ^ _s[_a], 8)\n'
        '    _s[_c] = (_s[_c] + _s[_d]) & 0xFFFFFFFF; _s[_b] = _rot(_s[_b] ^ _s[_c], 7)\n'
        'def _blk(_key, _ctr, _nonce):\n'
        '    _in = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574, *struct.unpack("<8I", _key), '
        '_ctr & 0xFFFFFFFF, *struct.unpack("<3I", _nonce)]\n'
        '    _s = _in[:]\n'
        '    for _ in range(10):\n'
        '        _q(_s, 0, 4, 8, 12); _q(_s, 1, 5, 9, 13); _q(_s, 2, 6, 10, 14); _q(_s, 3, 7, 11, 15)\n'
        '        _q(_s, 0, 5, 10, 15); _q(_s, 1, 6, 11, 12); _q(_s, 2, 7, 8, 13); _q(_s, 3, 4, 9, 14)\n'
        '    return struct.pack("<16I", *(((_s[_i] + _in[_i]) & 0xFFFFFFFF) for _i in range(16)))\n'
        'def _xor(_key, _ctr, _nonce, _data):\n'
        '    _out = bytearray(len(_data))\n'
        '    for _off in range(0, len(_data), 64):\n'
        '        _kp = _blk(_key, _ctr + _off // 64, _nonce); _ch = _data[_off:_off + 64]\n'
        '        _out[_off:_off + len(_ch)] = bytes(_a ^ _b for _a, _b in zip(_ch, _kp))\n'
        '    return bytes(_out)\n'
        'if len(_blob) < 2 + 12 + 16 or _blob[:2] != b"Z2":\n'
        '    raise RuntimeError("This notebook is out of date. Open the newest one from the ZYNK upscaler page.")\n'
        '_n, _c, _t = _blob[2:14], _blob[14:-16], _blob[-16:]\n'
        '_otk = _blk(_key, 0, _n)[:32]\n'
        '_r = int.from_bytes(_otk[:16], "little") & 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF\n'
        '_s = int.from_bytes(_otk[16:32], "little")\n'
        '_aad = b"z2"\n'
        '_pad = lambda _b: _b + b"\\x00" * ((16 - len(_b) % 16) % 16)\n'
        '_msg = _pad(_aad) + _pad(_c) + struct.pack("<QQ", len(_aad), len(_c))\n'
        '_acc = 0\n'
        'for _i in range(0, len(_msg), 16):\n'
        '    _acc = ((_acc + int.from_bytes(_msg[_i:_i + 16] + b"\\x01", "little")) * _r) % ((1 << 130) - 5)\n'
        '_tag = ((_acc + _s) & ((1 << 128) - 1)).to_bytes(16, "little")\n'
        'if not hmac.compare_digest(_t, _tag):\n'
        '    raise RuntimeError("This notebook is out of date. Open the newest one from the ZYNK upscaler page.")\n'
        'exec(compile(_xor(_key, 1, _n, _c), "<zynk>", "exec"), globals())\n'
    )
    unlock = (
        '#@title 1 · كود الوصول / Access Code { display-mode: "form" }\n'
        'ACCESS_CODE = ""  #@param {type:"string"}\n'
        "#@markdown انسخ كود ZYNK الحالي من موقع ZYNK (يتغيّر كل 15 دقيقة) أو من البوت بأمر `!code` في ديسكورد. "
        'الخلية الثانية لا تعمل إلا إذا نجح هنا التحقق.\n'
        '\n'
        'import json, urllib.request\n'
        'ZYNK_SITE = "https://zynk4k.vercel.app"\n'
        'ZYNK_UNLOCKED = False\n'
        '_code = ACCESS_CODE.strip().upper()\n'
        'if _code:\n'
        '    try:\n'
        '        _req = urllib.request.Request(ZYNK_SITE + "/api/access/redeem", method="POST",\n'
        '                                       headers={"Content-Type": "application/json", "User-Agent": "zynk-studio-colab"},\n'
        '                                       data=json.dumps({"code": _code}).encode("utf-8"))\n'
        '        with urllib.request.urlopen(_req, timeout=30) as _r:\n'
        '            _d = json.loads(_r.read() or b"{}")\n'
        '        ZYNK_UNLOCKED = bool(_d.get("ok"))\n'
        '    except Exception:\n'
        '        ZYNK_UNLOCKED = False\n'
        'if ZYNK_UNLOCKED:\n'
        '    print("✅ تم التحقق من الكود — شغّل الخلية الثانية.")\n'
        'else:\n'
        '    print("❌ الكود فارغ أو غير صالح أو انتهت صلاحيته (الكود يتغيّر كل 15 دقيقة) — انسخ الكود الحالي من موقع ZYNK '
        'أو نفّذ !code في ديسكورد ثم أعد تشغيل الخلية.")\n'
    )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "name": name, "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)},
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": unlock.splitlines(keepends=True),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": loader.splitlines(keepends=True),
            },
        ],
    }


def write(paths: list[Path], name: str) -> dict:
    meta = json.loads(LATEST.read_text(encoding='utf-8'))
    data = build(name)
    text = json.dumps(data, indent=1, ensure_ascii=False) + '\n'
    for path in paths:
        path.write_text(text, encoding='utf-8', newline='\n')
    return meta
