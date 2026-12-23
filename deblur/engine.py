"""Training and validation loops."""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
from torchvision.utils import save_image as tv_save_image
from tqdm import tqdm

from .config import save_config
from .data import build_datasets
from .losses import DeblurLoss
from .metrics import psnr, ssim
from .models import build_model
from .utils import EMA, get_device, load_checkpoint, save_checkpoint, seed_everything


def lr_at(it: int, cfg: dict) -> float:
    """Linear warmup followed by cosine decay."""
    t = cfg["train"]
    if it < t["warmup_iters"]:
        return t["lr"] * (it + 1) / t["warmup_iters"]
    progress = (it - t["warmup_iters"]) / max(1, t["iters"] - t["warmup_iters"])
    return t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1 + math.cos(math.pi * min(progress, 1.0)))


def _infinite(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def validate(model, loader, device, amp: bool, n_samples: int = 4) -> tuple[dict, torch.Tensor | None]:
    model.eval()
    sums = {"psnr": 0.0, "ssim": 0.0, "psnr_blurry": 0.0, "ssim_blurry": 0.0}
    n = 0
    samples = []
    for blurry, sharp in loader:
        blurry, sharp = blurry.to(device), sharp.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            pred = model(blurry)
        pred = pred.float().clamp(0, 1)
        sums["psnr"] += psnr(pred, sharp).sum().item()
        sums["ssim"] += ssim(pred, sharp).sum().item()
        sums["psnr_blurry"] += psnr(blurry, sharp).sum().item()
        sums["ssim_blurry"] += ssim(blurry, sharp).sum().item()
        n += blurry.shape[0]
        for i in range(blurry.shape[0]):
            if len(samples) < n_samples:
                samples.append(torch.stack([blurry[i], pred[i], sharp[i]]).cpu())
    metrics = {k: v / max(n, 1) for k, v in sums.items()}
    grid = None
    if samples:
        # one row per image: blurry | restored | sharp
        grid = make_grid(torch.cat(samples), nrow=3, padding=4)
    return metrics, grid


def train(cfg: dict, resume: str | None = None) -> Path:
    seed_everything(cfg.get("seed", 42))
    device = get_device()
    t = cfg["train"]
    amp = bool(t.get("amp", True)) and device.type == "cuda"
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else ""))

    run_dir = Path(cfg.get("output_dir", "runs")) / cfg["name"]
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    writer = SummaryWriter(str(run_dir))

    train_ds, val_ds = build_datasets(cfg)
    nw = cfg["data"].get("num_workers", 4)
    train_loader = DataLoader(
        train_ds,
        batch_size=t["batch_size"],
        shuffle=True,
        num_workers=nw,
        pin_memory=device.type == "cuda",
        persistent_workers=nw > 0,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=min(nw, 2))
    print(f"train images: {len(train_ds.files)} | val images: {len(val_ds)}")

    model = build_model(cfg["model"]).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    ema = EMA(model, t["ema_decay"])
    criterion = DeblurLoss(t["fft_weight"])
    opt = torch.optim.AdamW(
        model.parameters(), lr=t["lr"], betas=tuple(t["betas"]), weight_decay=t["weight_decay"]
    )

    start_it, best_psnr = 0, -1.0
    if resume:
        ck = load_checkpoint(resume, map_location=device)
        model.load_state_dict(ck["model"])
        ema.module.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        start_it, best_psnr = ck["iter"], ck.get("best_psnr", -1.0)
        print(f"resumed from {resume} at iter {start_it}")

    batches = _infinite(train_loader)
    model.train()
    running, t0 = 0.0, time.time()
    bar = tqdm(range(start_it, t["iters"]), initial=start_it, total=t["iters"], desc="train")

    def checkpoint_state(it):
        return dict(
            model=model.state_dict(), ema=ema.module.state_dict(), optimizer=opt.state_dict(),
            iter=it, best_psnr=best_psnr, cfg=cfg,
        )

    for it in bar:
        for g in opt.param_groups:
            g["lr"] = lr_at(it, cfg)
        blurry, sharp = next(batches)
        blurry = blurry.to(device, non_blocking=True)
        sharp = sharp.to(device, non_blocking=True)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            pred = model(blurry)
        loss, parts = criterion(pred, sharp)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if t.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        opt.step()
        ema.update(model)

        step = it + 1
        running += loss.item()
        if step % t["log_every"] == 0:
            avg = running / t["log_every"]
            running = 0.0
            writer.add_scalar("train/loss", avg, step)
            writer.add_scalar("train/lr", opt.param_groups[0]["lr"], step)
            for k, v in parts.items():
                writer.add_scalar(f"train/{k}", v.item(), step)
            bar.set_postfix(loss=f"{avg:.4f}", lr=f"{opt.param_groups[0]['lr']:.1e}")

        if step % t["val_every"] == 0 or step == t["iters"]:
            metrics, grid = validate(ema.module, val_loader, device, amp, t.get("n_samples", 4))
            for k, v in metrics.items():
                writer.add_scalar(f"val/{k}", v, step)
            if grid is not None:
                writer.add_image("val/blurry|restored|sharp", grid, step)
                tv_save_image(grid, run_dir / "samples" / f"iter_{step:07d}.png")
            improved = metrics["psnr"] > best_psnr
            if improved:
                best_psnr = metrics["psnr"]
                save_checkpoint(run_dir / "best.pt", **checkpoint_state(step))
            tqdm.write(
                f"[{step}] val PSNR {metrics['psnr']:.2f} dB (blurry input {metrics['psnr_blurry']:.2f}) | "
                f"SSIM {metrics['ssim']:.4f} (blurry {metrics['ssim_blurry']:.4f})"
                + (" *best*" if improved else "")
            )
            model.train()

        if step % t["save_every"] == 0 or step == t["iters"]:
            save_checkpoint(run_dir / "last.pt", **checkpoint_state(step))

    writer.close()
    print(f"done in {(time.time() - t0) / 60:.1f} min | best val PSNR {best_psnr:.2f} dB | {run_dir}")
    return run_dir
