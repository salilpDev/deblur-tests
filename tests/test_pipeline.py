import numpy as np
import pytest
import torch

from deblur.config import apply_override, load_config
from deblur.data.degradations import degrade, gaussian_kernel, motion_kernel
from deblur.losses import DeblurLoss
from deblur.metrics import psnr, ssim
from deblur.models import build_model
from deblur.utils import tiled_inference

CFG = load_config("configs/default.yaml")


@pytest.mark.parametrize("linear", [True, False])
def test_motion_kernel_normalized(linear):
    rng = np.random.default_rng(0)
    for _ in range(20):
        k = motion_kernel(31, int(rng.integers(5, 32)), rng, linear)
        assert k.shape == (31, 31)
        assert abs(k.sum() - 1) < 1e-4 and k.min() >= 0


def test_gaussian_kernel_normalized():
    k = gaussian_kernel(15, 2.0, 1.0, 0.7)
    assert abs(k.sum() - 1) < 1e-5


def test_degrade_changes_image_and_is_reproducible():
    img = torch.rand(3, 96, 96)
    cfg = dict(CFG["degradation"], p_sharp=0.0)
    a = degrade(img, cfg, np.random.default_rng(1))
    b = degrade(img, cfg, np.random.default_rng(1))
    assert a.shape == img.shape and 0 <= a.min() and a.max() <= 1
    assert torch.equal(a, b)
    assert not torch.allclose(a, img)
    assert psnr(a[None], img[None]).item() < 60


def test_metrics_identity():
    x = torch.rand(2, 3, 64, 64)
    assert torch.allclose(ssim(x, x), torch.ones(2), atol=1e-4)
    assert psnr(x, x).min() > 90


def test_model_shapes_with_odd_size():
    model = build_model(CFG["model"]).eval()
    x = torch.rand(1, 3, 67, 93)
    with torch.no_grad():
        assert model(x).shape == x.shape


def test_model_starts_as_identity():
    # the output conv is zero-initialised, so an untrained model returns its input unchanged
    model = build_model(CFG["model"]).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x), x)


def test_tiled_matches_full():
    # shallow model => small receptive field, so tiles see (almost) the same context as the full image
    shallow = dict(CFG["model"], enc_blocks=[1, 1], dec_blocks=[1, 1])
    model = build_model(shallow).eval()
    for blk in model.modules():  # un-zero the identity-init so the net actually does something
        if hasattr(blk, "beta"):
            torch.nn.init.normal_(blk.beta, std=0.5)
            torch.nn.init.normal_(blk.gamma, std=0.5)
    torch.nn.init.normal_(model.ending.weight, std=0.1)
    # smooth image (like a photo); white noise is a worst case for tile-border effects
    x = torch.nn.functional.interpolate(torch.rand(1, 3, 8, 9), size=(150, 170), mode="bilinear")[0]
    with torch.no_grad():
        full = model(x[None])[0]
        tiled = tiled_inference(model, x, tile=96, overlap=32, device="cpu")
    assert tiled.shape == full.shape
    assert (tiled - full).abs().mean() < 1e-2


def test_overfit_smoke():
    """Loss should drop when fitting one tiny batch."""
    torch.manual_seed(0)
    cfg = dict(CFG["model"], width=16, enc_blocks=[1, 1], dec_blocks=[1, 1], middle_blocks=1)
    model = build_model(cfg)
    sharp = torch.rand(2, 3, 32, 32)
    blurry = torch.nn.functional.avg_pool2d(sharp, 3, 1, 1)
    crit = DeblurLoss(0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    first = None
    for _ in range(30):
        loss, _ = crit(model(blurry), sharp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first


def test_config_override():
    cfg = {"a": {"b": 1}}
    apply_override(cfg, "a.b=2e-4")
    apply_override(cfg, "a.c=[1,2]")
    assert cfg["a"]["b"] == 2e-4 and cfg["a"]["c"] == [1, 2]
