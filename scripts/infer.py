"""Deblur real images (a file or a folder) with a trained checkpoint.

  uv run python scripts/infer.py --ckpt runs/nafnet_w32/best.pt --input blurry.jpg
  uv run python scripts/infer.py --ckpt runs/nafnet_w32/best.pt --input photos/ --out outputs/deblurred
"""
import argparse
from pathlib import Path

from tqdm import tqdm

from deblur.data.dataset import IMG_EXTS
from deblur.inference import deblur_image, load_model
from deblur.utils import get_device, load_image, save_image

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
    model = load_model(args.ckpt, device)

    src = Path(args.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not files:
        raise SystemExit(f"no images found in {src}")
    out_dir = Path(args.out)
    for f in tqdm(files, desc="deblurring"):
        res = deblur_image(model, load_image(f), tile=args.tile, overlap=args.overlap,
                           passes=args.passes, device=device)
        save_image(res, out_dir / f"{f.stem}_deblurred.png")
    print(f"saved {len(files)} image(s) to {out_dir}")
