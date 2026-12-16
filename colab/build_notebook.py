"""Writes ZYNK_Upscaler.ipynb (sealed notebook, same sealed payload as ZYNK_Upscaler_FINAL.ipynb).

Run after worker/pack.py and any bootstrap/worker edit:

    python worker/pack.py
    python colab/build_notebook.py
    python colab/build_notebook_final.py

The notebook carries no readable bootstrap code, no bundle pin and no key: cell 2 fetches the key from
/api/access/redeem for the current access code and opens the sealed payload (see colab/sealed_notebook.py).
"""
import sys
from pathlib import Path

COLAB = Path(__file__).resolve().parent
SITE = COLAB.parent
sys.path.insert(0, str(COLAB))
import sealed_notebook  # noqa: E402

OUT = COLAB / "ZYNK_Upscaler.ipynb"
# Vercel serves the site root, not colab/, so the page links a second copy there.
SERVED = SITE / "ZYNK_Upscaler.ipynb"


def main() -> None:
    meta = sealed_notebook.write([OUT, SERVED], OUT.name)
    print(f"{OUT.name} (+ {SERVED.parent.name}/{SERVED.name}): worker {meta['version']}  "
          f"{meta['sha256'][:16]}…  {meta['bytes']:,} bytes (sealed)")


if __name__ == "__main__":
    main()
