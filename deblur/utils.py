"""Seeding, EMA, checkpoints, image I/O and tiled inference."""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EMA:
    """Exponential moving average of model weights (used for validation and export)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.steps = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        # warm-up: early on, trust the live weights more so the EMA isn't stuck near init
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for e, m in zip(self.module.parameters(), model.parameters()):
            e.mul_(d).add_(m.detach(), alpha=1 - d)
        for e, m in zip(self.module.buffers(), model.buffers()):
            e.copy_(m)


def save_checkpoint(path: str | Path, **state) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    # Our checkpoints hold only tensors + plain python types.
    return torch.load(path, map_location=map_location, weights_only=True)


# ---------- image I/O ----------

def image_to_tensor(im: Image.Image) -> torch.Tensor:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_image(path: str | Path) -> torch.Tensor:
    return image_to_tensor(Image.open(path))


def save_image(img: torch.Tensor, path: str | Path) -> None:
    arr = (img.detach().clamp(0, 1).cpu() * 255.0 + 0.5).byte().permute(1, 2, 0).numpy()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


# ---------- inference ----------

@torch.no_grad()
def tiled_inference(
    model: nn.Module, img: torch.Tensor, tile: int = 512, overlap: int = 32, device=None,
    on_tile=None,
) -> torch.Tensor:
    """Run the model on an arbitrarily large CHW image by blending overlapping tiles.

    ``on_tile(done, total)``, if given, is called after each tile.
    """
    device = device or next(model.parameters()).device
    c, h, w = img.shape
    if h <= tile and w <= tile:
        res = model(img[None].to(device))[0].cpu()
        if on_tile:
            on_tile(1, 1)
        return res

    # The U-Net's strided convs are only shift-equivariant by multiples of 2**levels, so keep
    # every tile origin on that grid; otherwise tiles disagree with each other and seams show.
    align = max(16, getattr(model, "pad_multiple", 16))
    stride = max(align, (tile - overlap) // align * align)
    out = torch.zeros(c, h, w)
    weight = torch.zeros(1, h, w)

    # Blend mask: linear ramps over the overlap region, never exactly zero.
    ramp = torch.ones(tile)
    r = torch.linspace(0.05, 1.0, overlap)
    ramp[:overlap] = r
    ramp[-overlap:] = torch.minimum(ramp[-overlap:], r.flip(0))
    mask = (ramp[:, None] * ramp[None, :])[None]

    ys = list(range(0, max(h - tile, 0) + 1, stride))
    xs = list(range(0, max(w - tile, 0) + 1, stride))
    # Last tile: aligned origin, may be shorter than `tile` (the model pads internally).
    if ys[-1] + tile < h:
        ys.append(-(-(h - tile) // align) * align)
    if xs[-1] + tile < w:
        xs.append(-(-(w - tile) // align) * align)
    done, total = 0, len(ys) * len(xs)
    for y in ys:
        for x in xs:
            y1, x1 = min(y + tile, h), min(x + tile, w)
            patch = img[:, y:y1, x:x1][None].to(device)
            pred = model(patch)[0].cpu()
            m = mask[:, : y1 - y, : x1 - x]
            out[:, y:y1, x:x1] += pred * m
            weight[:, y:y1, x:x1] += m
            done += 1
            if on_tile:
                on_tile(done, total)
    return out / weight.clamp_min(1e-8)
