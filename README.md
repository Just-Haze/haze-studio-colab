# Haze Upscaler for Colab

The notebook and worker for Upscaler on [tikhaze.com/upscaler](https://tikhaze.com/upscaler): Boost, Crisp and Glide,
running on your own free Google Colab GPU. Your files go from your browser to your Colab session through a private
Cloudflare tunnel, usually on Haze's own address. They pass through Haze's connection on the way and Haze never stores them.

## Use it

1. [Open the notebook in Colab](https://colab.research.google.com/github/Just-Haze/haze-studio-colab/blob/main/HazeUpscaler.ipynb).
2. Runtime, Change runtime type, pick **T4 GPU**.
3. Press the play button on the cell.
4. Click **Connect to Haze** when it appears, and keep the Colab tab open while you work.

## Model choices and previews

Under Settings, pick an enhancement model in Crisp or Boost, or a motion model in Glide or Boost with a frame-rate change. Choose Standard to return to the built-in options. Model choices need you to be signed in on tikhaze.com; Standard does not. The worker downloads the selected variant automatically as an encrypted file, opens it in memory only and verifies its SHA-256. A new runtime downloads what it needs again. No manual model uploads are required.

Choose **Auto** to analyze a sample or set cleanup manually. **Preview first 2 seconds** renders a silent sample you can compare with your original before running the full video. Keep your tab open while the worker prepares the GPU on first use.

## Safety

- The cell's output contains a session token (it is inside the **Connect to Haze** link). Do not share a copy of the
  notebook that was saved with outputs; use Edit, Clear all outputs first. Running the cell again makes a new token.
- The notebook checks the SHA-256 of `bootstrap.py` and of the worker bundle in `dist/` before running either.

## What is here

- `HazeUpscaler.ipynb`: the notebook (one text cell, one code cell).
- `bootstrap.py`: checks for a GPU, installs the bundle, starts the worker and the tunnel.
- `dist/`: the worker bundle (`haze-upscaler-<version>.zip`) and `latest.json`, which says where to download it.
- `LICENSES.md`: licences of the models and libraries the worker uses.
