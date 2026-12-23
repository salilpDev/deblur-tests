"""Evaluate a checkpoint on the DIV2K validation set and save comparison images.

  uv run python scripts/evaluate.py --ckpt runs/nafnet_w32/best.pt
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from torchvision.utils import save_image as tv_save_image

from deblur.data import build_datasets
from deblur.engine import validate
from deblur.models import build_model
from deblur.utils import get_device, load_checkpoint

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None, help="defaults to the config stored in the checkpoint")
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--num-samples", type=int, default=8)
    args = ap.parse_args()

    device = get_device()
    ck = load_checkpoint(args.ckpt, map_location=device)
    cfg = ck["cfg"]
    cfg["data"]["num_workers"] = 0
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ck["ema"])

    _, val_ds = build_datasets(cfg)
    loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    amp = device.type == "cuda"
    metrics, grid = validate(model, loader, device, amp, n_samples=args.num_samples)

    print(f"checkpoint iter {ck['iter']} | {len(val_ds)} validation images")
    print(f"  blurry input : PSNR {metrics['psnr_blurry']:.2f} dB | SSIM {metrics['ssim_blurry']:.4f}")
    print(f"  model output : PSNR {metrics['psnr']:.2f} dB | SSIM {metrics['ssim']:.4f}")
    print(f"  gain         : {metrics['psnr'] - metrics['psnr_blurry']:+.2f} dB")
    if grid is not None:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        tv_save_image(grid, out / "comparison.png")
        print(f"saved {out / 'comparison.png'}  (columns: blurry | restored | sharp)")
