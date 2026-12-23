"""Export a trained model to ONNX (needs:  uv sync --extra onnx).

  uv run python scripts/export_onnx.py --ckpt runs/nafnet_w32/best.pt --out deblur.onnx
The exported model accepts any height/width (NCHW float32 in [0,1]).
"""
import argparse

import torch

from deblur.models import build_model
from deblur.utils import load_checkpoint

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="deblur.onnx")
    args = ap.parse_args()

    ck = load_checkpoint(args.ckpt)
    model = build_model(ck["cfg"]["model"])
    model.load_state_dict(ck["ema"])
    model.eval()
    dummy = torch.rand(1, 3, 256, 256)
    torch.onnx.export(
        model, dummy, args.out,
        input_names=["blurry"], output_names=["restored"],
        dynamic_axes={"blurry": {0: "n", 2: "h", 3: "w"}, "restored": {0: "n", 2: "h", 3: "w"}},
        opset_version=17,
    )
    print(f"exported {args.out}")
