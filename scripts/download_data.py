"""Download DIV2K and prepare training sub-images.   uv run python scripts/download_data.py"""
import argparse

from deblur.data.download import prepare_div2k

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data", help="where to store the dataset")
    ap.add_argument("--keep-zips", action="store_true", help="don't delete the zip archives after extraction")
    args = ap.parse_args()
    prepare_div2k(args.root, keep_zips=args.keep_zips)
