"""Auto: reads a few frames (luma, 0-255, native resolution) and sets the six clean-up sliders. Pure functions.

- Noise: Immerkaer's fast estimate (a Laplacian-difference kernel), only on the flattest third of the picture, where
  real detail cannot pass for grain.
- Compression: how much bigger the jumps across the 8x8 block edges are than the jumps inside blocks.
- Blur: the Crete-Roffet no-reference score (0 sharp, 1 blurry): how little the picture changes when blurred again.
"""
import math

import cv2
import numpy as np

_LAPLACE = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def _noise_sigma(y: np.ndarray) -> float:
    r = np.abs(cv2.filter2D(y, -1, _LAPLACE, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    smooth = cv2.GaussianBlur(y, (0, 0), 1.5)
    grad = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))[1:-1, 1:-1]
    flat = grad <= np.percentile(grad, 33)
    return float(math.sqrt(math.pi / 2) / 6 * r[flat].mean()) if flat.any() else 0.0


def _blockiness(y: np.ndarray) -> float:
    def ratio(d: np.ndarray) -> float:
        idx = np.arange(d.shape[1])
        edge = (idx + 1) % 8 == 0
        return float((d[:, edge].mean() + 0.5) / (d[:, ~edge].mean() + 0.5))
    if min(y.shape) < 32:
        return 1.0
    return (ratio(np.abs(np.diff(y, axis=1))) + ratio(np.abs(np.diff(y, axis=0)).T)) / 2


def _blur(y: np.ndarray) -> float:
    scores = []
    for axis, k in ((0, (1, 9)), (1, (9, 1))):
        b = cv2.blur(y, k)
        df = np.abs(np.diff(y, axis=axis))[1:-1, 1:-1]
        db = np.abs(np.diff(b, axis=axis))[1:-1, 1:-1]
        s_f = float(df.sum())
        if s_f < 1e-6:
            return 0.0
        scores.append((s_f - float(np.maximum(0, df - db).sum())) / s_f)
    return max(scores)


def measure(luma: np.ndarray) -> dict:
    y = np.asarray(luma, np.float32)
    return {'noise_sigma': round(_noise_sigma(y), 4), 'blockiness': round(_blockiness(y), 4), 'blur': round(_blur(y), 4)}


def _ramp(v: float, start: float, full: float) -> float:
    return min(100.0, max(0.0, (v - start) / (full - start) * 100))


def _five(v: float) -> int:
    return int(min(100, max(0, round(v / 5) * 5)))


def analyze(lumas: list[np.ndarray], w: int, h: int) -> dict:
    """Slider values (multiples of 5) and one plain line saying what was found. w x h is the source's size."""
    ms = [measure(f) for f in lumas]
    med = {k: float(np.median([m[k] for m in ms])) for k in ms[0]}
    noise = _ramp(med['noise_sigma'], NOISE_FROM, NOISE_FULL)
    compression = _ramp(med['blockiness'], BLOCK_FROM, BLOCK_FULL)
    deblur = _ramp(med['blur'], BLUR_FROM, BLUR_FULL)
    # A little Sharpen for a soft picture, less when it is grainy or blocky (sharpening grows both).
    sharpen = min(40.0, _ramp(med['blur'], SOFT_FROM, BLUR_FROM) * 0.4) * (1 - 0.7 * noise / 100) * (1 - 0.8 * compression / 100)
    if deblur >= 30:
        sharpen = min(sharpen, 20.0)
    short = min(w, h)
    detail = (70 if short < 720 else 55 if short < 1080 else 45) - 0.25 * noise
    dehalo = 30 if (sharpen >= 20 or deblur >= 20 or compression >= 40) else 10
    out = {'compression': _five(compression), 'noise': _five(noise), 'sharpen': _five(sharpen),
           'detail': _five(min(90, max(20, detail))), 'deblur': _five(deblur), 'dehalo': dehalo}
    out['summary'] = summary(out)
    return out


def summary(v: dict) -> str:
    found = []
    for key, light, heavy in (('noise', 'some grain', 'heavy grain'), ('compression', 'some blocks', 'heavy blocks'),
                              ('deblur', 'a little soft', 'blurry')):
        if v[key] >= 50:
            found.append(heavy)
        elif v[key] >= 20:
            found.append(light)
    if not found:
        return 'Looks clean, so only light clean-up.'
    text = found[0] if len(found) == 1 else ', '.join(found[:-1]) + ' and ' + found[-1]
    return f'Found {text}.'


# Where each slider starts and where it reaches 100. Measured on tests/test_auto.py's frames: luma noise sigma is
# 0 clean, 2.7 and 5.4 for RGB noise of 4 and 8; blockiness 1.0 clean, 1.4 at JPEG quality 30, 1.87 at 10;
# blur 0.17 clean, 0.31 after JPEG, 0.46 and 0.70 after a Gaussian blur of 1.2 and 2.5.
NOISE_FROM, NOISE_FULL = 1.0, 5.0
BLOCK_FROM, BLOCK_FULL = 1.08, 1.68
BLUR_FROM, BLUR_FULL = 0.40, 0.70
SOFT_FROM = 0.25
