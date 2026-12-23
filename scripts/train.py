"""Train the deblurring model.

  uv run python scripts/train.py --config configs/default.yaml
  uv run python scripts/train.py --quick                       # ~2000-iter sanity run
  uv run python scripts/train.py --resume runs/nafnet_w32/last.pt
  uv run python scripts/train.py --set train.batch_size=4 data.num_workers=2
"""
import argparse

from deblur.config import load_config
from deblur.engine import train

if __name__ == "__main__":  # required on Windows for DataLoader workers
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--quick", action="store_true", help="short sanity-check run")
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set, quick=args.quick)
    train(cfg, resume=args.resume)
