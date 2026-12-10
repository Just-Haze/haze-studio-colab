# Haze GPU Studio for Colab

The notebook and worker for GPU Studio on [tikhaze.com/gpu](https://tikhaze.com/gpu): Boost, Crisp, Glide, Lift and Echo,
running on your own free Google Colab GPU. Your files go from your browser to your Colab session through a private
Cloudflare tunnel; Haze's servers never see them.

## Use it

1. [Open the notebook in Colab](https://colab.research.google.com/github/Just-Haze/haze-studio-colab/blob/main/HazeStudio.ipynb).
2. Runtime, Change runtime type, pick **T4 GPU**.
3. Press the play button on the cell.
4. Click **Connect to Haze** when it appears, and keep the Colab tab open while you work.

## Safety

- The cell's output contains a session token (it is inside the **Connect to Haze** link). Do not share a copy of the
  notebook that was saved with outputs; use Edit, Clear all outputs first. Running the cell again makes a new token.
- The notebook checks the SHA-256 of `bootstrap.py` and of the worker bundle in `dist/` before running either.

## What is here

- `HazeStudio.ipynb`: the notebook (one text cell, one code cell).
- `bootstrap.py`: checks for a GPU, installs the bundle, starts the worker and the tunnel.
- `dist/`: the worker bundle (`haze-studio-<version>.zip`) and `latest.json`, which says where to download it.
- `LICENSES.md`: licences of the models and libraries the worker uses.
