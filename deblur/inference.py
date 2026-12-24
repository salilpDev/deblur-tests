"""Model loading and inference shared by the command line script and the web UI."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, ImageOps

from .models import build_model
from .utils import load_checkpoint, tiled_inference

MAX_PIXELS = 50_000_000


def load_model(path: str | Path, device) -> nn.Module:
    """Build the model stored in a checkpoint and load its EMA weights, ready for inference."""
    # load through the CPU so the checkpoint's optimizer state never occupies GPU memory
    ck = load_checkpoint(path, map_location="cpu")
    model = build_model(ck["cfg"]["model"])
    model.load_state_dict(ck["ema"])
    return model.to(device).eval()


def deblur_image(
    model: nn.Module, img: torch.Tensor, tile: int = 512, overlap: int = 32, passes: int = 1,
    device=None, on_tile=None,
) -> torch.Tensor:
    """Run ``passes`` rounds of tiled inference on a CHW image.

    ``on_tile(done, total)``, if given, counts tiles across all passes.
    """
    device = torch.device(device or next(model.parameters()).device)
    res = img
    for i in range(passes):
        step = None
        if on_tile:
            def step(done, total, i=i):
                on_tile(i * total + done, passes * total)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            res = tiled_inference(model, res, tile=tile, overlap=overlap, device=device, on_tile=step)
    return res.float()


# ---------- checkpoints ----------

def list_checkpoints(runs_dir: str | Path) -> list[str]:
    """Checkpoints under ``runs_dir`` as relative paths: ``best.pt`` files first, then newest first."""
    runs_dir = Path(runs_dir)
    found = [p for p in runs_dir.rglob("*.pt") if p.is_file()]
    found.sort(key=lambda p: (p.name != "best.pt", -p.stat().st_mtime_ns))
    return [p.relative_to(runs_dir).as_posix() for p in found]


def resolve_checkpoint(runs_dir: str | Path, name: str) -> Path:
    """Turn a listed checkpoint name into its path; anything not listed is rejected."""
    if name not in list_checkpoints(runs_dir):
        raise ValueError(f"Unknown checkpoint: {name}")
    return Path(runs_dir) / name


class ModelCache:
    """Keeps the most recently used model loaded, reloading it if the file changes."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.key = None
        self.model = None

    def get(self, path: str | Path) -> nn.Module:
        stat = Path(path).stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key != self.key:
            self.key = self.model = None  # free the old model before loading the new one
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.model = load_model(path, self.device)
            self.key = key
        return self.model


# ---------- uploads ----------

def prepare_image(path: str | Path) -> tuple[Image.Image, list[str]]:
    """Open an uploaded image as upright RGB, plus notes about changes worth telling the user.

    Raises ``ValueError`` with a user-facing message if the image cannot be used.
    """
    unreadable = "This file could not be read as an image. It may be damaged or in an unsupported format."
    limit = f"The limit is {MAX_PIXELS / 1e6:g} megapixels."
    notes: list[str] = []
    try:
        im = Image.open(path)
    except Image.DecompressionBombError as e:
        raise ValueError(f"This image is too large. {limit}") from e
    except (OSError, SyntaxError, ValueError) as e:
        raise ValueError(unreadable) from e

    with im:
        w, h = im.size
        if w * h > MAX_PIXELS:  # the header is enough to know this; nothing is decoded yet
            raise ValueError(f"This image is {w} x {h} ({w * h / 1e6:.1f} megapixels). {limit}")
        if im.mode in ("I", "F") or im.mode.startswith("I;16"):
            raise ValueError("16-bit and 32-bit images are not supported. Export an 8-bit copy and upload that.")
        try:
            im.load()
            out = ImageOps.exif_transpose(im)
            if out.has_transparency_data:
                rgba = out.convert("RGBA")
                if rgba.getchannel("A").getextrema()[0] < 255:
                    notes.append("Transparent areas were filled with white.")
                out = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
            out = out.convert("RGB")
        except (OSError, SyntaxError, ValueError) as e:
            raise ValueError(unreadable) from e
    return out, notes
