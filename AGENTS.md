# AGENTS.md — Just-Haze/haze-studio-colab (ZYNK Colab)

This repository is the public GitHub home of the **ZYNK Upscaler Colab notebook** for
https://zynk4k.vercel.app. It was previously Haze Upscaler 3.x; those files are frozen under `legacy/haze/` and must
not be edited or deleted for new work (kept only for reference/rollback).

## Ground rules

1. **Canonical sources live in the workbench** at `sites/zynk/` (`colab/`, `worker/`, site assets). Mirror changes
   here from there; keep `worker/`, `colab/`, `bootstrap.py` and the sealed notebooks in sync.
2. **Never commit secrets**: `ZYNK_CODE_KEY` lives only in Vercel env / `sites/zynk/.env.local` (64 hex chars). No
   `.env.local`, keys, or unsealed worker zips in git. Never print the key.
3. **Sealed artifacts only**: worker bundles are `Z2` ChaCha20-Poly1305 blobs (`worker/dist/zynk-studio-<ver>.bin`)
   pinned by version + SHA-256 in `colab/sealed_notebook.py`; notebooks are sealed with the same key and gate on
   `POST /api/access/redeem`. The key is never in the notebook or bundle.
4. **Current notebook = worker 1.11.0** (`ZYNK_Upscaler_FINAL.ipynb`, `ZYNK_Upscaler.ipynb`, `HazeUpscaler.ipynb` alias).
   Only the four decrypted Topaz ONNX models are used: `proteus` (Proteus 4), `iris` (Iris 3), `apollo` (Apollo 8),
   `chronos` (Chronos 2). No Boost/Crisp/Glide/Topaz-engine stack, no new PyTorch model families.
5. **Large binaries stay on Vercel**: models and `worker/dist/ort/` wheel parts are served from
   `https://zynk4k.vercel.app/worker/dist/`; do not commit them to GitHub (100 MB file limit, repo size).
6. **Do not downgrade these fixes**:
   - `media.mux()`: `-shortest` only on the slow-motion stretched-audio branch; normal audio copy keeps every frame.
   - `jobs.py`: live `done/total/elapsedS/idleS/busy` fields, `expected_steps` 1 for proteus/motion, reading step
     returns 0.01 so the bar climbs 1–99%.
   - `encode.py`: `auto` uses H.265 only if `hevc_nvenc` works; faster CPU presets.
   - `bootstrap.py`: pinned ONNX Runtime GPU wheel preinstall with `%` progress; Serveo + Pinggy + Cloudflare
     tunnels (host list in connect link); `wait_dns` for Cloudflare; sealed `Z2`/legacy `Z1` open.
   - `upscaler.js` (site): polling continues after SSE ends, skips SSE on Serveo/Pinggy, same-origin service-worker native download bridge (`/__zynk-dl/`),
     no File System Access `.crswap` files, same-origin `/__zynk-dl/` service-worker download bridge (native browser download, no `.crswap`), Serveo downloads last.
7. **Docs are part of the change**: update this file, `README.md`, and the workbench `sites/zynk/README.md` /
   `docs/MAP.md` whenever versions, bundle hashes, notebook pins or links change.

## Rebuild

```bash
# needs ZYNK_CODE_KEY in env or .env.local
python worker/pack.py
python colab/build_notebook.py
python colab/build_notebook_final.py
```

Then copy the rebuilt sealed notebook(s) to the workbench `sites/zynk/`, deploy the site, and mirror the worker
bundle + notebooks here. For the Cloudflare-hosted site, the site "Open in Colab" buttons point at this repo's
`ZYNK_Upscaler_FINAL.ipynb`.

## Legacy

`legacy/haze/` holds the old Haze Upscaler 3.x `bootstrap.py`, `HazeUpscaler.ipynb`, `dist/haze-upscaler-3.*.zip`,
banner and its old AGENTS/README. Treat it as read-only history.
