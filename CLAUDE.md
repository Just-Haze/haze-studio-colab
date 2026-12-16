# CLAUDE.md — Just-Haze/haze-studio-colab (ZYNK Colab)

Read `AGENTS.md` in this repository first; it is the authoritative guide for this repo.

Short version:
- This repo hosts the sealed **ZYNK Upscaler** Colab notebook and worker mirror for https://zynk4k.vercel.app.
- Canonical sources: workbench `sites/zynk/` (`colab/`, `worker/`). Sync changes there → here.
- Worker 1.11.0, ChaCha20-Poly1305 `Z2` sealed bundles, pinned ONNX Runtime wheel, Serveo + Pinggy + Cloudflare tunnels.
- Never commit `.env.local`, `ZYNK_CODE_KEY`, unsealed zips, models or wheel parts (served from the Vercel site).
- `legacy/haze/` is frozen old Haze 3.x history — do not edit.
- Rebuild: `python worker/pack.py`, `python colab/build_notebook.py`, `python colab/build_notebook_final.py`.
