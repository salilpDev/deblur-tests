"""Synthetic blur: turns a sharp image into a realistic blurry one.

All functions work on float32 CHW tensors in [0, 1] and take a numpy Generator so
results are reproducible (validation) or random (training).
"""
from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


def gaussian_kernel(size: int, sigma_x: float, sigma_y: float, theta: float) -> np.ndarray:
    """(Optionally anisotropic, rotated) 2D Gaussian kernel, normalized to sum 1."""
    size = _odd(size)
    ax = np.arange(size, dtype=np.float64) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    c, s = np.cos(theta), np.sin(theta)
    xr = c * xx + s * yy
    yr = -s * xx + c * yy
    k = np.exp(-0.5 * ((xr / sigma_x) ** 2 + (yr / sigma_y) ** 2))
    return (k / k.sum()).astype(np.float32)


def _splat(kernel: np.ndarray, x: float, y: float) -> None:
    """Add unit mass at fractional position (x, y) with bilinear weights."""
    h, w = kernel.shape
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - x0, y - y0
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            xi, yi = x0 + dx, y0 + dy
            if 0 <= xi < w and 0 <= yi < h:
                kernel[yi, xi] += wx * wy


def motion_kernel(size: int, length: int, rng: np.random.Generator, linear: bool) -> np.ndarray:
    """Motion blur kernel: a straight line, or a smooth random camera-shake trajectory."""
    size = _odd(size)
    length = max(2, min(int(length), size - 2))
    kernel = np.zeros((size, size), dtype=np.float64)
    center = (size - 1) / 2.0
    n_pts = max(length * 4, 16)

    if linear:
        angle = rng.uniform(0, np.pi)
        t = np.linspace(-0.5, 0.5, n_pts) * length
        xs = center + t * np.cos(angle)
        ys = center + t * np.sin(angle)
    else:
        # Smooth random walk: heading changes slowly, speed varies a little.
        angle = rng.uniform(0, 2 * np.pi)
        pos = np.zeros((n_pts, 2))
        step = length / n_pts
        curvature = rng.uniform(0.05, 0.4)
        for i in range(1, n_pts):
            angle += rng.normal(0, curvature)
            speed = step * rng.uniform(0.5, 1.5)
            pos[i] = pos[i - 1] + speed * np.array([np.cos(angle), np.sin(angle)])
        pos -= pos.mean(axis=0)
        # Keep trajectory inside the kernel support.
        extent = np.abs(pos).max()
        limit = center - 1
        if extent > limit:
            pos *= limit / extent
        xs, ys = center + pos[:, 0], center + pos[:, 1]

    for x, y in zip(xs, ys):
        _splat(kernel, float(x), float(y))
    total = kernel.sum()
    if total <= 0:
        kernel[size // 2, size // 2] = 1.0
        total = 1.0
    return (kernel / total).astype(np.float32)


def apply_kernel(img: torch.Tensor, kernel: np.ndarray) -> torch.Tensor:
    """Convolve every channel of a CHW image with a 2D kernel (reflect padding)."""
    c, h, w = img.shape
    k = torch.from_numpy(kernel).to(img.dtype)
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    x = img.unsqueeze(0)
    # reflect padding requires pad < dim; fall back to replicate for tiny images
    mode = "reflect" if (ph < h and pw < w) else "replicate"
    x = F.pad(x, (pw, pw, ph, ph), mode=mode)
    weight = k.expand(c, 1, kh, kw).contiguous()
    return F.conv2d(x, weight, groups=c).squeeze(0)


def jpeg_compress(img: torch.Tensor, quality: int) -> torch.Tensor:
    arr = (img.clamp(0, 1) * 255.0 + 0.5).byte().permute(1, 2, 0).numpy()
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(out).permute(2, 0, 1).contiguous()


def sample_kernel(cfg: dict, rng: np.random.Generator) -> np.ndarray:
    max_k = _odd(cfg.get("max_kernel_size", 31))
    if rng.random() < cfg.get("p_gaussian", 0.5):
        lo, hi = cfg.get("gaussian_sigma", [0.5, 4.0])
        sx = rng.uniform(lo, hi)
        if rng.random() < cfg.get("p_anisotropic", 0.5):
            sy = rng.uniform(lo, hi)
            theta = rng.uniform(0, np.pi)
        else:
            sy, theta = sx, 0.0
        size = min(max_k, _odd(2 * int(np.ceil(3 * max(sx, sy))) + 1))
        return gaussian_kernel(size, sx, sy, theta)
    lo, hi = cfg.get("motion_length", [5, 31])
    length = int(rng.integers(lo, hi + 1))
    linear = rng.random() < cfg.get("p_linear_motion", 0.3)
    return motion_kernel(max_k, length, rng, linear)


def degrade(sharp: torch.Tensor, cfg: dict, rng: np.random.Generator) -> torch.Tensor:
    """sharp: CHW float [0,1]  ->  blurry CHW float [0,1]."""
    if rng.random() < cfg.get("p_sharp", 0.0):
        return sharp.clone()
    out = apply_kernel(sharp, sample_kernel(cfg, rng))
    if rng.random() < cfg.get("p_noise", 0.0):
        lo, hi = cfg.get("noise_sigma", [0.0, 0.02])
        sigma = rng.uniform(lo, hi)
        noise = torch.from_numpy(rng.standard_normal(out.shape).astype(np.float32))
        out = out + sigma * noise
    out = out.clamp(0, 1)
    if rng.random() < cfg.get("p_jpeg", 0.0):
        lo, hi = cfg.get("jpeg_quality", [60, 95])
        out = jpeg_compress(out, int(rng.integers(lo, hi + 1)))
    return out
