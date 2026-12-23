"""Training losses: Charbonnier (smooth L1) + frequency-domain L1."""
from __future__ import annotations

import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target) ** 2 + self.eps2).mean()


class FFTLoss(nn.Module):
    """L1 distance between 2D FFTs; penalises missing high-frequency detail."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # FFT is not supported in half precision -> compute in float32
        # "ortho" keeps coefficient magnitudes on the same scale as pixel values, so the
        # fft_weight is independent of patch size (unnormalised FFT would swamp the pixel loss).
        fp = torch.fft.rfft2(pred.float(), norm="ortho")
        ft = torch.fft.rfft2(target.float(), norm="ortho")
        return (fp - ft).abs().mean()


class DeblurLoss(nn.Module):
    def __init__(self, fft_weight: float = 0.05):
        super().__init__()
        self.char = CharbonnierLoss()
        self.fft = FFTLoss()
        self.fft_weight = fft_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
        l_char = self.char(pred.float(), target.float())
        loss = l_char
        parts = {"charbonnier": l_char.detach()}
        if self.fft_weight > 0:
            l_fft = self.fft(pred, target)
            loss = loss + self.fft_weight * l_fft
            parts["fft"] = l_fft.detach()
        return loss, parts
