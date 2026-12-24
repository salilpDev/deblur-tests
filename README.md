# Image Deblurring Pipeline (PyTorch)

Train a NAFNet model that turns blurry photos into sharp ones. Training pairs are created on the fly
by degrading sharp DIV2K images with random Gaussian/motion blur, noise and JPEG artifacts.

## Setup (Windows, RTX 50-series needs CUDA 12.8 wheels, already configured)
```powershell
uv sync
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name())"
uv run pytest
```

## Workflow
```powershell
# 1. Download DIV2K (~3.5 GB) and cut training sub-images
uv run python scripts/download_data.py

# 2. Quick sanity run (~2000 iters)
uv run python scripts/train.py --quick

# 3. Full training (100k iters; resumable)
uv run python scripts/train.py
uv run python scripts/train.py --resume runs/nafnet_w32/last.pt
uv run tensorboard --logdir runs

# 4. Evaluate (blurry-input vs model PSNR/SSIM + comparison image)
uv run python scripts/evaluate.py --ckpt runs/nafnet_w32/best.pt

# 5. Deblur your own images (any size; tiled)
uv run python scripts/infer.py --ckpt runs/nafnet_w32/best.pt --input photo.jpg

# 6. Deblur in the browser
uv run --extra ui python scripts/app.py
```
For the browser UI, open the printed address; it needs a trained checkpoint under `runs/`.
Config overrides: `--set train.batch_size=4 data.num_workers=2 model.width=48`.
Out of GPU memory? Lower `train.batch_size` / `data.patch_size`, or `--tile 256` at inference.

## Layout
- `configs/default.yaml`: all hyperparameters
- `deblur/data/`: degradations (blur kernels), dataset, DIV2K download
- `deblur/models/nafnet.py`: model; `losses.py`, `metrics.py`: Charbonnier+FFT loss, PSNR/SSIM
- `deblur/engine.py`: train/validate loop (AMP bf16, EMA, cosine LR, checkpoints, TensorBoard)
- `deblur/inference.py`: model loading and inference shared by `infer.py` and the UI; `deblur/ui.py`: web UI
- `scripts/`: download, train, evaluate, infer, app (`uv sync --extra ui`), export_onnx (`uv sync --extra onnx`)

Note: the model is trained on *synthetic* blur; it works best on blur similar to the training distribution.
