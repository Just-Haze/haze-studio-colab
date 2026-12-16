# ZYNK Upscaler — Google Colab

The Colab notebook and worker for **ZYNK Studio** ([zynk4k.vercel.app](https://zynk4k.vercel.app)):
2× upscaling and clean-up with the decrypted Topaz **Proteus 4 / Iris 3** ONNX models, and frame interpolation / slow
motion with **Apollo 8 / Chronos 2** — on your own free Google Colab GPU.

Your files travel from your browser to your own Colab session through a private tunnel; ZYNK's servers never see them,
and they are gone when the session ends.

> This repository was previously **Haze Upscaler** (3.x). The old notebook, bootstrap, bundles and docs are kept under
> [`legacy/haze/`](legacy/haze/) for reference; the root files are now the ZYNK Colab.

## Use it

1. [Open the notebook in Colab](https://colab.research.google.com/github/Just-Haze/haze-studio-colab/blob/main/ZYNK_Upscaler_FINAL.ipynb)
   (or `HazeUpscaler.ipynb`, kept as an alias of the same sealed notebook).
2. **Runtime → Change runtime type → T4 GPU**.
3. Copy the current **Access Code** from https://zynk4k.vercel.app/codes (it changes every 15 minutes) or run `!code`
   on the ZYNK Discord, paste it into cell 1 and press play.
4. Press play on cell 2. The card shows each step: GPU check, sealed worker download/check, pinned ONNX Runtime GPU
   wheel download (with `%`), worker start, and a **Connect to ZYNK** button when ready.
5. Keep the Colab tab open while you work. Click **Connect to ZYNK** to open the studio; closing the Colab tab stops the
   session.

The sealed notebook is also mirrored at https://zynk4k.vercel.app/ZYNK_Upscaler_FINAL.ipynb and
`ZYNK_Upscaler.ipynb`.

## What is here

| Path | What it is |
|---|---|
| `ZYNK_Upscaler_FINAL.ipynb` | The current **sealed** ZYNK notebook (worker 1.11.0). Cell 1 checks the access code; cell 2 redeems the code for the key, opens the ChaCha20-Poly1305 payload, and runs the bootstrap inside it. |
| `ZYNK_Upscaler.ipynb` | Same sealed build (served copy name). |
| `HazeUpscaler.ipynb` | Same sealed notebook under the old repository filename so existing GitHub-Colab links keep working. |
| `bootstrap.py` | Readable copy of the bootstrap embedded (sealed) inside the notebook: GPU check, bundle install/verify, pinned ONNX Runtime GPU wheel install, Serveo + Pinggy + Cloudflare tunnels, connect card. |
| `colab/` | Notebook build sources: `seal.py` (ChaCha20-Poly1305 AEAD, legacy `Z1` open support), `sealed_notebook.py`, `build_notebook.py`, `build_notebook_final.py`, `bootstrap.py`. |
| `worker/zynk_studio/` | Worker source (FastAPI server, uploads, job queue, ONNX tools `proteus`/`motion`, ONNX Runtime install/loader, encoder/export, mux). |
| `worker/dist/zynk-studio-1.11.0.bin` + `worker/dist/latest.json` | The current **sealed** worker bundle (pinned by version + SHA-256 in the notebook). |
| `LICENSES.md` | Licences of the models and libraries the worker uses. |
| `legacy/haze/` | Frozen previous Haze Upscaler repo contents (old bootstrap, notebook, dist zips, banner, README/AGENTS). |

Large binaries are **not** committed here: the four decrypted ONNX models (`worker/dist/*.onnx*`), the pinned
`onnxruntime-gpu` wheel parts (`worker/dist/ort/`) and the older sealed worker bundles are served from
`https://zynk4k.vercel.app/worker/dist/`. The worker downloads and SHA-256-verifies them on first use. Building or
running the notebook only needs this repository and that site.

## How it works

- **Access gate + encryption**: the notebook payload and worker bundle are `Z2` blobs sealed with **ChaCha20-Poly1305
  (RFC 8439)** using the 256-bit `ZYNK_CODE_KEY` from the site's server environment. The notebook has no key, no
  readable bootstrap and no worker pin; `POST /api/access/redeem` returns the key only for a currently valid code.
- **Worker 1.11.0**: decrypted Topaz ONNX models only (`proteus` = Proteus 4 / Iris 3, `motion` = Apollo 8 / Chronos 2).
  Pinned `onnxruntime-gpu` wheel per Colab image (`(CUDA 13, cp313)` → 1.32.0 cu13, mirrored in 6 parallel parts;
  CUDA 12 → 1.24.4), preinstalled during cell 2 into `/tmp/.zynk-cache/wheels`; `onnxruntime.preload_dlls()` loads
  CUDA/cuDNN from Colab's PyTorch wheels. `/api/status` reports `onnx: {ort, providers, sessions, pool}`.
- **Speed & output**: Proteus/Iris run tiles across a pool of ONNX sessions (default 4) with Fast/Balanced/Quality
  speed modes; auto export uses H.265 only when NVENC is available, otherwise fast CPU H.264; `media.mux()` no longer
  trims video with `-shortest` on normal audio copy (fixes "damaged file" with AAC sources).
- **Tunnels**: Serveo (SSH, instant DNS), Pinggy (SSH over 443, instant DNS, 60 min) and a Cloudflare quick tunnel are
  started together; the connect link carries every ready host (`#c=host1,host2,...~token`). The studio fails over
  between hosts for API calls, job polling and downloads; Serveo cuts long streams/downloads at ~9 MB, so downloads
  prefer Pinggy/Cloudflare first. Job progress polls `/api/jobs` every 0.8 s (SSE only on Cloudflare) and shows the live
  frame counter and 1–99% bar.
- **Fixed in 1.11.0** (this notebook): full-frame audio mux, smooth progress bar, Pinggy third tunnel, download retry +
  byte-count verification, ONNX runtime preinstall with progress, parallel tiles, session failover and H.264 export.

## Rebuild (maintainers)

The canonical sources live in the workbench at `sites/zynk/` and are mirrored here. To rebuild from this repo:

```bash
# needs ZYNK_CODE_KEY (64 hex chars) in the environment or .env.local next to this README
python worker/pack.py                 # -> worker/dist/zynk-studio-<ver>.bin + latest.json (Z2, ChaCha20-Poly1305)
python colab/build_notebook.py        # -> colab/ZYNK_Upscaler.ipynb + ./ZYNK_Upscaler.ipynb
python colab/build_notebook_final.py  # -> colab/ZYNK_Upscaler_FINAL.ipynb + ./ZYNK_Upscaler_FINAL.ipynb
```

The notebook pins the bundle URL (`https://zynk4k.vercel.app/worker/dist/zynk-studio-<ver>.bin`), version and
SHA-256 from `worker/dist/latest.json`; bump `worker/zynk_studio/__init__.py` (`VERSION`) before rebuilding and deploy
the new sealed bundle to the site (as well as mirroring it here). Never commit `.env.local`, `ZYNK_CODE_KEY`, or
plain (unsealed) worker zips.

## Safety

- Do not share a copy of the notebook saved with outputs: the cell output contains your private connect link (the
  token is in the URL fragment, which the browser never sends to a server, but screenshots/copies leak it). Use
  **Edit → Clear all outputs** before sharing.
- Running the cell again makes a new token; closing the Colab tab ends the session and its tunnel.
- `bootstrap.py` checks the worker bundle's SHA-256 and opens it in memory with the key from `/api/access/redeem`;
  no plain zip is written to disk.
- The old Haze 3.x files under `legacy/haze/` are frozen history and are not used by the ZYNK notebook.
