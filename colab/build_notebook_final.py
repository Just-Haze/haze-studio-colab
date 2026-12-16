#!/usr/bin/env python3
"""Build the final ZYNK notebook: ZYNK_Upscaler_FINAL.ipynb

Same sealed notebook as build_notebook.py: cell 2 is a small loader that gets the key from /api/access/redeem (only
returned for a currently valid code), opens the sealed payload (ChaCha20-Poly1305 AEAD, RFC 8439, standard library
only) and exec()s colab/bootstrap.py + the bundle pin. The key is not in the notebook; the worker bundle itself is
sealed too (worker/pack.py), so without a valid code neither the code nor the pin can be read.

Regenerate with:  python colab/build_notebook_final.py   (run worker/pack.py first)
"""
import sys
from pathlib import Path

COLAB = Path(__file__).resolve().parent
SITE = COLAB.parent
sys.path.insert(0, str(COLAB))
import sealed_notebook  # noqa: E402

OUT = COLAB / "ZYNK_Upscaler_FINAL.ipynb"
SERVED = SITE / "ZYNK_Upscaler_FINAL.ipynb"


def main() -> None:
    meta = sealed_notebook.write([OUT, SERVED], OUT.name)
    print(f"{OUT.name} (+ {SERVED.parent.name}/{SERVED.name}): worker {meta['version']}  "
          f"{meta['sha256'][:16]}…  {meta['bytes']:,} bytes (sealed)")


if __name__ == "__main__":
    main()
