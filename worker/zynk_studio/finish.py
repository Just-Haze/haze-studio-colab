"""Finishing maths on GPU tensors (N, C, H, W, values 0-1): sharpen, dehalo and slider blends."""
import math

import torch
import torch.nn.functional as F


def blend(base: torch.Tensor, result: torch.Tensor, s: float) -> torch.Tensor:
    """s = 0 keeps base, s = 1 is the result."""
    if s <= 0:
        return base
    if s >= 1:
        return result
    return base + (result - base) * s


def _gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, math.ceil(3 * sigma))
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-(t * t) / (2 * sigma * sigma))
    k = (k / k.sum()).to(x.dtype)
    c = x.shape[1]
    pad = F.pad(x, (radius, radius, radius, radius), mode='replicate')
    pad = F.conv2d(pad, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(pad, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def unsharp(x: torch.Tensor, amount: float, sigma: float = 1.0) -> torch.Tensor:
    """Unsharp mask: adds back `amount` times the detail above a Gaussian blur."""
    if amount <= 0:
        return x
    return (x + (x - _gaussian(x, sigma)) * amount).clamp(0, 1)


def dehalo(out: torch.Tensor, ref: torch.Tensor, strength: float, window: int) -> torch.Tensor:
    """Pulls `out` back inside the local min/max of `ref` (an odd window), so rings and halos past an edge are cut."""
    if strength <= 0:
        return out
    pad = window // 2
    hi = F.max_pool2d(ref, window, stride=1, padding=pad)
    lo = -F.max_pool2d(-ref, window, stride=1, padding=pad)
    return blend(out, torch.minimum(torch.maximum(out, lo), hi), strength)


def sharpen_amount(sharpen: int) -> float:
    """The Sharpen slider (0-100) as an unsharp amount."""
    return 1.5 * sharpen / 100
