"""Deblur real images (a file or a folder) with a trained checkpoint.

  uv run python scripts/infer.py --ckpt runs/nafnet_w32/best.pt --input blurry.jpg
  uv run python scripts/infer.py --ckpt runs/nafnet_w32/best.pt --input photos/ --out outputs/deblurred
"""
import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from deblur.data.dataset import IMG_EXTS
from deblur.models import build_model
from deblur.utils import get_device, load_checkpoint, load_image, save_image, tiled_inference

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out", default="outputs/deblurred")
    ap.add_argument("--tile", type=int, default=512, help="tile size for large images (lower if out of memory)")
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--passes", type=int, default=1)
    args = ap.parse_args()

    device = get_device()
    ck = load_checkpoint(args.ckpt, map_location=device)
    model = build_model(ck["cfg"]["model"]).to(device)
    model.load_state_dict(ck["ema"])
    model.eval()

    src = Path(args.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not files:
        raise SystemExit(f"no images found in {src}")
    out_dir = Path(args.out)
    for f in tqdm(files, desc="deblurring"):
        res = load_image(f)
        
        for i in range(args.passes):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                res = tiled_inference(model, res, tile=args.tile, overlap=args.overlap, device=device)
                
        save_image(res.float(), out_dir / f"{f.stem}_deblurred.png")
    print(f"saved {len(files)} image(s) to {out_dir}")
