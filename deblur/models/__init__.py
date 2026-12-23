from __future__ import annotations

import torch.nn as nn

from .nafnet import NAFNet


def build_model(model_cfg: dict) -> nn.Module:
    name = model_cfg.get("name", "nafnet").lower()
    if name == "nafnet":
        return NAFNet(
            width=model_cfg.get("width", 32),
            middle_blocks=model_cfg.get("middle_blocks", 2),
            enc_blocks=tuple(model_cfg.get("enc_blocks", (1, 1, 2, 4))),
            dec_blocks=tuple(model_cfg.get("dec_blocks", (1, 1, 1, 1))),
        )
    raise ValueError(f"Unknown model: {name}")


__all__ = ["build_model", "NAFNet"]
