"""PSNR and SSIM in pure PyTorch. Inputs are NCHW float tensors in [0, 1]."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Per-image PSNR (dB), shape (N,)."""
    mse = ((pred.clamp(0, 1) - target) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / (mse + eps))


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None, dtype=None) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return g[:, None] @ g[None, :]


def ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Per-image mean SSIM, shape (N,)."""
    pred = pred.clamp(0, 1).float()
    target = target.float()
    c = pred.shape[1]
    w = _gaussian_window(window_size, 1.5, pred.device, pred.dtype)
    w = w.expand(c, 1, window_size, window_size).contiguous()

    def filt(x):
        return F.conv2d(x, w, groups=c)

    mu_x, mu_y = filt(pred), filt(target)
    mu_xx, mu_yy, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x = filt(pred * pred) - mu_xx
    sig_y = filt(target * target) - mu_yy
    sig_xy = filt(pred * target) - mu_xy
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / ((mu_xx + mu_yy + c1) * (sig_x + sig_y + c2))
    return s.flatten(1).mean(1)
