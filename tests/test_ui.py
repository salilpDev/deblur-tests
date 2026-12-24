import itertools

import pytest
import torch
from PIL import Image

pytest.importorskip("gradio")

from deblur import ui  # noqa: E402
from deblur.inference import ModelCache  # noqa: E402
from deblur.models import build_model  # noqa: E402
from deblur.utils import save_checkpoint  # noqa: E402

TINY = {"name": "nafnet", "width": 8, "enc_blocks": [1, 1], "dec_blocks": [1, 1], "middle_blocks": 1}


@pytest.fixture(autouse=True)
def force_cpu(monkeypatch):
    monkeypatch.setattr(ui, "get_device", lambda: torch.device("cpu"))


@pytest.fixture
def dirs(tmp_path):
    runs, work = tmp_path / "runs", tmp_path / "work"
    work.mkdir()
    save_checkpoint(runs / "tiny/best.pt", ema=build_model(TINY).state_dict(), cfg={"model": TINY})
    return runs, work


def _image(path, size=(300, 200)):
    Image.new("RGB", size, "teal").save(path)
    return str(path)


def _run(dirs, image, model="tiny/best.pt"):
    runs, work = dirs
    return list(ui.run_deblur(ModelCache("cpu"), runs, work, image, model, 1, 256, 32))


def test_validate_settings():
    for tile, overlap, passes in itertools.product((256, 1024), (16, 128), (1, 5)):
        assert ui.validate_settings(tile, overlap, passes) == (tile, overlap, passes)
    for tile, overlap, passes in [(512, 0, 1), (512, 512, 1), (512, 600, 1), (512, 32, 0),
                                  (300, 32, 1), (512, 40, 1), (512, 32, 1.5), (None, 32, 1)]:
        with pytest.raises(ValueError):
            ui.validate_settings(tile, overlap, passes)


def test_build_ui_with_and_without_checkpoints(dirs, tmp_path):
    ui.build_ui(dirs[0], dirs[1])
    ui.build_ui(tmp_path / "empty", dirs[1])


@pytest.mark.parametrize("size", [(300, 200), (2100, 40)])  # the second needs a reduced preview
def test_handler_produces_full_size_png(dirs, tmp_path, size):
    states = _run(dirs, _image(tmp_path / "photo.jpg", size))
    assert states[0][1]["interactive"] is False
    upload, button, _, compare, status, download = states[-1]
    assert upload["interactive"] is True and button["interactive"] is True
    result = download["value"]
    assert result.endswith("photo_deblurred.png")
    assert Image.open(result).size == size
    assert max(Image.open(compare["value"][0]).size) <= ui.PREVIEW_MAX
    assert Image.open(compare["value"][1]).size == Image.open(compare["value"][0]).size
    assert ("Preview reduced" in status) == (size[0] > ui.PREVIEW_MAX)


def _assert_failed(states, message):
    upload, button, _, _, status, download = states[-1]
    assert upload["interactive"] is True and button["interactive"] is True
    assert "status error" in status and message in status
    assert download["visible"] is False


def test_handler_errors_leave_controls_enabled(dirs, tmp_path, monkeypatch):
    good = _image(tmp_path / "good.png")
    (tmp_path / "bad.png").write_text("not an image")
    _assert_failed(_run(dirs, None), "Choose an image first.")
    _assert_failed(_run(dirs, str(tmp_path / "bad.png")), "could not be read")

    (dirs[0] / "tiny/broken.pt").write_bytes(b"junk")
    _assert_failed(_run(dirs, good, "tiny/broken.pt"), "could not be loaded")

    def out_of_memory(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("simulated")

    monkeypatch.setattr(ui, "deblur_image", out_of_memory)
    _assert_failed(_run(dirs, good), "ran out of memory")

    def unexpected(*args, **kwargs):
        raise RuntimeError("<simulated>")

    monkeypatch.setattr(ui, "deblur_image", unexpected)
    _assert_failed(_run(dirs, good), "Something went wrong")
