import os

import numpy as np
import pytest
import torch
from PIL import Image

from deblur import inference
from deblur.inference import (ModelCache, deblur_image, list_checkpoints, load_model, prepare_image,
                              resolve_checkpoint)
from deblur.models import build_model
from deblur.utils import save_checkpoint, tiled_inference

TINY = {"name": "nafnet", "width": 8, "enc_blocks": [1, 1], "dec_blocks": [1, 1], "middle_blocks": 1}


def _save(path, model=None):
    model = model or build_model(TINY)
    save_checkpoint(path, ema=model.state_dict(), cfg={"model": TINY})
    return path


@pytest.mark.parametrize("tile", [128, 48])  # single tile, then several
def test_untrained_model_returns_input(tmp_path, tile):
    model = load_model(_save(tmp_path / "best.pt"), "cpu")
    x = torch.rand(3, 80, 100)
    out = deblur_image(model, x, tile=tile, overlap=16, passes=2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x)


def test_passes_match_repeated_tiled_inference(tmp_path):
    torch.manual_seed(0)
    source = build_model(TINY)
    torch.nn.init.normal_(source.ending.weight, std=0.1)
    model = load_model(_save(tmp_path / "best.pt", source), "cpu")
    x = torch.rand(3, 80, 100)
    once = tiled_inference(model, x, tile=48, overlap=16, device="cpu")
    twice = tiled_inference(model, once, tile=48, overlap=16, device="cpu")
    out = deblur_image(model, x, tile=48, overlap=16, passes=2)
    assert not torch.allclose(out, once)
    assert torch.equal(out, twice)


@pytest.mark.parametrize("tile", [128, 48])
def test_progress_reaches_total(tmp_path, tile):
    model = load_model(_save(tmp_path / "best.pt"), "cpu")
    calls = []
    deblur_image(model, torch.rand(3, 80, 100), tile=tile, overlap=16, passes=3,
                 on_tile=lambda done, total: calls.append((done, total)))
    total = calls[0][1]
    assert total % 3 == 0
    assert calls == [(i, total) for i in range(1, total + 1)]


def test_checkpoint_listing_and_resolving(tmp_path):
    runs = tmp_path / "runs"
    assert list_checkpoints(runs) == []
    for i, name in enumerate(["a/best.pt", "a/last.pt", "b/best.pt", "b/last.pt"]):
        _save(runs / name)
        os.utime(runs / name, (1000 + i, 1000 + i))
    assert list_checkpoints(runs) == ["b/best.pt", "a/best.pt", "b/last.pt", "a/last.pt"]
    assert resolve_checkpoint(runs, "a/best.pt") == runs / "a/best.pt"
    _save(tmp_path / "x.pt")
    for bad in ["../x.pt", str(tmp_path / "x.pt"), str(runs / "a/best.pt"), None]:
        with pytest.raises(ValueError):
            resolve_checkpoint(runs, bad)


def test_model_cache_reloads_changed_file(tmp_path):
    path = _save(tmp_path / "best.pt")
    os.utime(path, (1000, 1000))
    cache = ModelCache("cpu")
    first = cache.get(path)
    assert cache.get(path) is first
    os.utime(path, (2000, 2000))
    assert cache.get(path) is not first


def test_prepare_applies_exif_rotation(tmp_path):
    exif = Image.Exif()
    exif[274] = 6  # stored sideways
    Image.new("RGB", (40, 20), "red").save(tmp_path / "r.jpg", exif=exif)
    im, notes = prepare_image(tmp_path / "r.jpg")
    assert im.mode == "RGB" and im.size == (20, 40) and notes == []


def test_prepare_fills_transparency_with_white(tmp_path):
    rgba = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
    rgba.putpixel((0, 0), (0, 0, 0, 0))
    rgba.save(tmp_path / "t.png")
    im, notes = prepare_image(tmp_path / "t.png")
    assert im.getpixel((0, 0)) == (255, 255, 255) and im.getpixel((1, 1)) == (255, 0, 0)
    assert notes == ["Transparent areas were filled with white."]


def test_prepare_rejects_bad_files(tmp_path, monkeypatch):
    (tmp_path / "text.png").write_text("not an image")
    noise = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(noise).save(tmp_path / "ok.png")
    (tmp_path / "cut.png").write_bytes((tmp_path / "ok.png").read_bytes()[:2000])
    Image.fromarray(np.zeros((8, 8), dtype=np.uint16)).save(tmp_path / "deep.png")
    for name, message in [("text.png", "could not be read"), ("cut.png", "could not be read"),
                          ("deep.png", "16-bit")]:
        with pytest.raises(ValueError, match=message):
            prepare_image(tmp_path / name)
    monkeypatch.setattr(inference, "MAX_PIXELS", 1000)
    with pytest.raises(ValueError, match="64 x 64"):
        prepare_image(tmp_path / "ok.png")
