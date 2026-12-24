"""Datasets that yield (blurry, sharp) pairs, creating the blur on the fly."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .degradations import degrade

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Image folder not found: {folder}. Run `uv run python scripts/download_data.py` first."
        )
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")
    return files


def load_rgb(path: str | Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class DeblurDataset(Dataset):
    """
    train mode: random crop + flip/rot90 + random degradation (fresh every call).
    val mode:   deterministic center crop + degradation seeded by image index.
    """

    def __init__(
        self,
        folder: str | Path,
        degradation_cfg: dict,
        patch_size: int = 256,
        train: bool = True,
        val_crop: int = 512,
        max_images: int | None = None,
        epoch_length: int | None = None,
        seed: int = 0,
    ):
        self.files = list_images(folder)
        if max_images:
            self.files = self.files[:max_images]
        self.cfg = degradation_cfg
        self.patch = patch_size
        self.train = train
        self.val_crop = val_crop
        self.seed = seed
        # In train mode we can pretend the dataset is larger (several crops per image).
        self.epoch_length = epoch_length or len(self.files)

    def __len__(self) -> int:
        return self.epoch_length if self.train else len(self.files)

    def _crop(self, img: torch.Tensor, size: int, rng: np.random.Generator | None) -> torch.Tensor:
        _, h, w = img.shape
        if h < size or w < size:  # pad tiny images by reflection
            ph, pw = max(0, size - h), max(0, size - w)
            img = torch.nn.functional.pad(img[None], (0, pw, 0, ph), mode="replicate")[0]
            _, h, w = img.shape
        if rng is None:  # center crop
            top, left = (h - size) // 2, (w - size) // 2
        else:
            top = int(rng.integers(0, h - size + 1))
            left = int(rng.integers(0, w - size + 1))
        return img[:, top : top + size, left : left + size]

    def __getitem__(self, idx: int):
        if self.train:
            # Seed from OS entropy via numpy so each DataLoader worker/call differs.
            rng = np.random.default_rng()
            sharp = load_rgb(self.files[idx % len(self.files)])
            sharp = self._crop(sharp, self.patch, rng)
            if rng.random() < 0.5:
                sharp = sharp.flip(-1)
            if rng.random() < 0.5:
                sharp = sharp.flip(-2)
            sharp = torch.rot90(sharp, int(rng.integers(0, 4)), dims=(1, 2))
        else:
            rng = np.random.default_rng(self.seed + idx)
            sharp = self._crop(load_rgb(self.files[idx]), self.val_crop, None)
        sharp = sharp.contiguous()
        blurry = degrade(sharp, self.cfg, rng)
        return blurry, sharp


def build_datasets(cfg: dict) -> tuple[DeblurDataset, DeblurDataset]:
    d, deg = cfg["data"], cfg["degradation"]
    train_ds = DeblurDataset(
        d["train_dir"], 
        deg, 
        patch_size=d["patch_size"], 
        train=True, 
        seed=cfg.get("seed", 0)
    )
    val_ds = DeblurDataset(
        d["val_dir"],
        deg,
        train=False,
        val_crop=d["val_crop"],
        max_images=d.get("val_max_images"),
        seed=10_000,
    )
    return train_ds, val_ds
