"""Gradio web interface for deblurring one image (see scripts/app.py)."""
from __future__ import annotations

import html
import tempfile
import time
import traceback
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from .inference import ModelCache, deblur_image, list_checkpoints, prepare_image, resolve_checkpoint
from .utils import get_device, image_to_tensor, save_image

PREVIEW_MAX = 2048  # long side of the images given to the comparison slider

# (minimum, maximum, step, default)
PASSES = (1, 5, 1, 1)
TILE = (256, 1024, 128, 512)
OVERLAP = (16, 128, 16, 32)

BUTTON_LABEL = "Deblur image"
EMPTY_TEXT = "Your before and after comparison will appear here."
NO_MODEL_TEXT = (
    "No trained model found in runs/. Train one with the steps in the README, or copy a "
    "checkpoint to runs/<name>/best.pt, then reload this page."
)


# ---------- style ----------

_teal = gr.themes.Color(
    name="deblur_teal", c50="#eef8f7", c100="#d5eeec", c200="#addedb", c300="#86cfca", c400="#5cc2bc",
    c500="#2f9a96", c600="#0f6e6e", c700="#0c5a5a", c800="#0a4646", c900="#083535", c950="#0c1f1e",
)
_gray = gr.themes.Color(
    name="deblur_gray", c50="#f4f5f6", c100="#ecedee", c200="#d9dcdf", c300="#c3c6ca", c400="#a3a6ab",
    c500="#80848a", c600="#5d6167", c700="#34373c", c800="#1d1f22", c900="#141517", c950="#0e0f10",
)


def _both(name: str, light: str, dark: str) -> dict:
    return {name: light, f"{name}_dark": dark}


THEME = gr.themes.Base(
    primary_hue=_teal,
    neutral_hue=_gray,
    font=["Segoe UI Variable", "Segoe UI", "system-ui", "sans-serif"],
    font_mono=["Consolas", "ui-monospace", "monospace"],
).set(
    **_both("body_background_fill", "#F4F5F6", "#141517"),
    **_both("background_fill_primary", "#FFFFFF", "#1D1F22"),
    **_both("background_fill_secondary", "#F4F5F6", "#141517"),
    **_both("block_background_fill", "#FFFFFF", "#1D1F22"),
    **_both("input_background_fill", "#FFFFFF", "#141517"),
    **_both("block_label_background_fill", "#FFFFFF", "#1D1F22"),
    **_both("block_title_background_fill", "transparent", "transparent"),
    **_both("border_color_primary", "#D9DCDF", "#34373C"),
    **_both("block_border_color", "#D9DCDF", "#34373C"),
    **_both("input_border_color", "#D9DCDF", "#34373C"),
    **_both("input_border_color_focus", "#0F6E6E", "#5CC2BC"),
    **_both("body_text_color", "#1C1D1F", "#ECEDEE"),
    **_both("block_title_text_color", "#1C1D1F", "#ECEDEE"),
    **_both("block_label_text_color", "#1C1D1F", "#ECEDEE"),
    **_both("body_text_color_subdued", "#5D6167", "#A3A6AB"),
    **_both("block_info_text_color", "#5D6167", "#A3A6AB"),
    color_accent="#0F6E6E",  # no _dark variant; see CSS
    **_both("slider_color", "#0F6E6E", "#5CC2BC"),
    **_both("loader_color", "#0F6E6E", "#5CC2BC"),
    **_both("button_primary_background_fill", "#0F6E6E", "#5CC2BC"),
    **_both("button_primary_background_fill_hover", "#0C5A5A", "#86CFCA"),
    **_both("button_primary_border_color", "#0F6E6E", "#5CC2BC"),
    **_both("button_primary_text_color", "#FFFFFF", "#0C1F1E"),
    **_both("button_secondary_background_fill", "#FFFFFF", "#1D1F22"),
    **_both("button_secondary_border_color", "#D9DCDF", "#34373C"),
    **_both("button_secondary_text_color", "#1C1D1F", "#ECEDEE"),
    body_text_size="15px",
    input_text_size="15px",
    block_title_text_size="14px",
    block_title_text_weight="600",
    block_label_text_size="14px",
    block_label_text_weight="600",
    block_info_text_size="13px",
    button_large_text_size="15px",
    block_radius="10px",
    container_radius="10px",
    input_radius="6px",
    button_large_radius="6px",
    button_medium_radius="6px",
    button_small_radius="6px",
    block_border_width="1px",
    input_border_width="1px",
    block_shadow="none",
    block_shadow_dark="none",
    input_shadow="none",
    input_shadow_focus="none",
    button_primary_shadow="none",
    button_secondary_shadow="none",
    block_padding="16px",
    layout_gap="16px",
)

CSS = """
.dark { --color-accent: #5CC2BC; }
.dark input[type="range"] { --neutral-200: #34373C; }  /* unfilled part of the slider */
.flush { --block-padding: 0px; }  /* align the HTML blocks with the components around them */
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; }
#header { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
          gap: 8px 24px; padding: 8px 0; }
#header h1 { margin: 0; font-size: 28px; font-weight: 600; line-height: 1.25; }
#header p { margin: 0; color: var(--body-text-color-subdued); }
#header .device { font-size: 13px; }
#main { gap: 24px; align-items: flex-start; }
.placeholder { display: flex; align-items: center; justify-content: center; min-height: 480px;
               padding: 32px; text-align: center; color: var(--body-text-color-subdued);
               background: var(--block-background-fill); border-radius: 10px;
               border: 1px solid var(--block-border-color); }
.status { min-height: 1.5em; font-variant-numeric: tabular-nums; color: var(--body-text-color-subdued); }
.status.error { color: #A3341F; }
.dark .status.error { color: #F0937F; }
button:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 2px solid var(--color-accent) !important; outline-offset: 2px; }
/* progress: fill the placeholder, with the tile count and timer under the bar instead of over it */
#results .wrap.full { min-height: 480px; }
#results .meta-text-center { top: calc(50% + 32px); left: 0; transform: none; }
@media (max-width: 860px) { #controls, #results { min-width: 100% !important; } }
"""

LAUNCH_STYLE = {"theme": THEME, "css": CSS, "footer_links": []}


# ---------- logic ----------

def validate_settings(tile, overlap, passes) -> tuple[int, int, int]:
    """Check the settings server-side; values outside these ranges break or stall tiling."""
    checked = []
    for label, value, (lo, hi, step, _) in (
        ("Tile size", tile, TILE), ("Tile overlap", overlap, OVERLAP), ("Passes", passes, PASSES),
    ):
        if value is None or not lo <= value <= hi or (value - lo) % step:
            raise ValueError(f"{label} must be from {lo} to {hi} in steps of {step}.")
        checked.append(int(value))
    return tuple(checked)


def _status(text: str = "", error: bool = False) -> str:
    cls = "status error" if error else "status"
    return f'<div class="{cls}" role="status">{html.escape(text)}</div>'


def _placeholder(text: str = EMPTY_TEXT) -> str:
    return f'<div class="placeholder">{html.escape(text)}</div>'


def _controls(enabled: bool):
    """Updates for the upload and the button."""
    label = BUTTON_LABEL if enabled else "Deblurring..."
    return gr.update(interactive=enabled), gr.update(interactive=enabled, value=label)


def _no_result(status: str, placeholder: str = EMPTY_TEXT):
    """Updates for the placeholder, comparison slider, status line and download button."""
    return (
        gr.update(value=_placeholder(placeholder), visible=True),
        gr.update(value=None, visible=False),
        status,
        gr.update(value=None, visible=False),
    )


def _previews(before: Image.Image, full_path: Path) -> tuple[str, str, bool]:
    """Files for the comparison slider, reduced if the image is very large."""
    folder = full_path.parent
    reduced = max(before.size) > PREVIEW_MAX
    after_path = full_path
    if reduced:
        before = before.copy()
        before.thumbnail((PREVIEW_MAX, PREVIEW_MAX), Image.LANCZOS)
        after_path = folder / "preview_after.png"
        with Image.open(full_path) as after:
            after.resize(before.size, Image.LANCZOS).save(after_path)
    before_path = folder / "preview_before.png"
    before.save(before_path)
    return str(before_path), str(after_path), reduced


def run_deblur(cache: ModelCache, runs_dir, work_dir, image_path, model_name, passes, tile, overlap,
               on_tile=None):
    """Handle one click. Yields (upload, button, placeholder, slider, status, download) updates.

    Always ends with a state that has the controls enabled, rather than raising.
    """
    yield (*_controls(False), *_no_result(_status(), placeholder=""))

    def failed(message: str):
        return (*_controls(True), *_no_result(_status(message, error=True)))

    out_of_memory = False
    try:
        if not list_checkpoints(runs_dir):
            yield failed(NO_MODEL_TEXT)
            return
        if not image_path:
            yield failed("Choose an image first.")
            return
        try:
            tile, overlap, passes = validate_settings(tile, overlap, passes)
            image, notes = prepare_image(image_path)
        except ValueError as e:
            yield failed(str(e))
            return

        start = time.perf_counter()
        try:
            model = cache.get(resolve_checkpoint(runs_dir, model_name))
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception:
            traceback.print_exc()
            yield failed("This model file could not be loaded. Choose another one.")
            return

        result = deblur_image(model, image_to_tensor(image), tile=tile, overlap=overlap,
                              passes=passes, device=cache.device, on_tile=on_tile)
        full_path = Path(tempfile.mkdtemp(dir=work_dir)) / f"{Path(image_path).stem}_deblurred.png"
        save_image(result, full_path)
        before_path, after_path, reduced = _previews(image, full_path)

        summary = (f"{image.width} x {image.height}, {passes} pass{'es' if passes > 1 else ''}, "
                   f"tile {tile}, overlap {overlap}, {time.perf_counter() - start:.1f} s.")
        if reduced:
            notes.append("Preview reduced; the download is full size.")
        yield (
            *_controls(True),
            gr.update(visible=False),
            gr.update(value=(before_path, after_path), visible=True),
            _status(" ".join([summary, *notes])),
            gr.update(value=str(full_path), visible=True),
        )
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        out_of_memory = True  # handled below, once the traceback no longer holds GPU tensors
    except Exception:
        traceback.print_exc()
        yield failed("Something went wrong. Details are in the terminal.")

    if out_of_memory:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        yield failed("The GPU ran out of memory. Try a smaller tile size.")


# ---------- layout ----------

def _slider(spec, label: str, info: str) -> gr.Slider:
    lo, hi, step, default = spec
    return gr.Slider(lo, hi, value=default, step=step, label=label, info=info)


def build_ui(runs_dir, work_dir) -> gr.Blocks:
    device = get_device()
    cache = ModelCache(device)
    device_text = torch.cuda.get_device_name() if device.type == "cuda" else "Running on CPU (slower)"

    def model_state():
        """Updates for the model list and the button, and the matching status line."""
        names = list_checkpoints(runs_dir)
        return (
            gr.update(choices=names, value=names[0] if names else None),
            gr.update(interactive=bool(names)),
            _status("" if names else NO_MODEL_TEXT),
        )

    def clear_result():
        return _no_result(_status("" if list_checkpoints(runs_dir) else NO_MODEL_TEXT))

    def on_click(payload, model_name, passes, tile, overlap, progress=gr.Progress()):
        def on_tile(done, total):
            progress((done, total), desc="Deblurring", unit="tiles")

        progress(0, desc="Preparing")
        # preprocessing is off, so the upload arrives as Gradio's file description
        path = payload.get("path") if payload else None
        yield from run_deblur(cache, runs_dir, work_dir, path, model_name, passes, tile, overlap, on_tile)

    names = list_checkpoints(runs_dir)
    with gr.Blocks(title="Deblur") as demo:
        gr.HTML(
            '<div id="header"><div><h1>Deblur</h1>'
            "<p>Sharpen a blurry photo. Everything runs on this computer.</p></div>"
            f'<p class="device">{html.escape(device_text)}</p></div>',
            elem_classes="flush",
        )
        with gr.Row(elem_id="main"):
            with gr.Column(scale=0, min_width=360, elem_id="controls"):
                # image_mode=None keeps the original file, which prepare_image needs
                upload = gr.Image(label="Blurry image", type="filepath", image_mode=None,
                                  sources=["upload", "clipboard"], height=240, buttons=[])
                model = gr.Dropdown(
                    names, value=names[0] if names else None, label="Model", filterable=False,
                    info="Best is the version that scored highest in validation. Last is the most recent save.",
                )
                passes = _slider(PASSES, "Passes", "Runs the result through the model again. More passes "
                                 "can sharpen further but may exaggerate artifacts.")
                tile = _slider(TILE, "Tile size", "Large images are processed in squares of this size. "
                               "Lower it if you run out of memory.")
                overlap = _slider(OVERLAP, "Tile overlap", "How far neighboring squares blend. Raise it if "
                                  "you see seams; it takes longer. Only matters when the image is larger "
                                  "than one tile.")
                button = gr.Button(BUTTON_LABEL, variant="primary", size="lg", interactive=bool(names))
            with gr.Column(scale=1, min_width=460, elem_id="results"):
                placeholder = gr.HTML(_placeholder(), elem_classes="flush")
                compare = gr.ImageSlider(label="Before and After", type="filepath", interactive=False,
                                         visible=False, max_height=640, buttons=["fullscreen"])
                status = gr.HTML(_status("" if names else NO_MODEL_TEXT), elem_classes="flush")
                download = gr.DownloadButton("Download full-size PNG", visible=False)

        results = [placeholder, compare, status, download]
        # preprocess=False: Gradio would otherwise open the upload itself and fail on a bad file
        # with a message of its own. run_deblur validates every input.
        button.click(on_click, [upload, model, passes, tile, overlap], [upload, button, *results],
                     preprocess=False, trigger_mode="once", concurrency_limit=1,
                     show_progress_on=placeholder)
        # not .change, which would also fire while the upload is being locked
        upload.upload(clear_result, None, results, show_progress="hidden")
        upload.clear(clear_result, None, results, show_progress="hidden")
        demo.load(model_state, None, [model, button, status], show_progress="hidden")
    return demo
