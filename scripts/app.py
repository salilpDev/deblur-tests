"""Deblur images in the browser (local only).

  uv run --extra ui python scripts/app.py
  uv run --extra ui python scripts/app.py --port 7860 --runs-dir runs
"""
import argparse
import os
import tempfile
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=None, help="default: the first free port from 7860")
    ap.add_argument("--runs-dir", default=str(Path(__file__).resolve().parents[1] / "runs"),
                    help="folder searched for checkpoints")
    args = ap.parse_args()

    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # must be set before gradio is imported
    try:
        import gradio  # noqa: F401
    except ModuleNotFoundError:
        raise SystemExit("The UI needs an extra: run `uv sync --extra ui`")
    from deblur.ui import LAUNCH_STYLE, build_ui

    # uploads and results live here and are removed on exit
    with tempfile.TemporaryDirectory(prefix="deblur-ui-", ignore_cleanup_errors=True) as tmp:
        os.environ["GRADIO_TEMP_DIR"] = tmp
        app = build_ui(args.runs_dir, tmp)
        app.queue().launch(server_name="127.0.0.1", server_port=args.port, share=False, **LAUNCH_STYLE)
