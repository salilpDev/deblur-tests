"""Download DIV2K high-res images and cut the training set into sub-images."""
from __future__ import annotations

import zipfile
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm

BASE_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
ARCHIVES = {
    "train": "DIV2K_train_HR.zip",
    "valid": "DIV2K_valid_HR.zip",
}


def download_file(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    """Download with resume support (HTTP Range) and a progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    resume_from = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}
    with requests.get(url, stream=True, headers=headers, timeout=60) as r:
        if r.status_code == 416:  # already fully downloaded
            part.replace(dest)
            return
        r.raise_for_status()
        if resume_from and r.status_code != 206:  # server ignored Range -> restart
            resume_from = 0
        total = int(r.headers.get("content-length", 0)) + resume_from
        mode = "ab" if resume_from else "wb"
        with open(part, mode) as f, tqdm(
            total=total, initial=resume_from, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for data in r.iter_content(chunk):
                f.write(data)
                bar.update(len(data))
    part.replace(dest)


def _safe_extract(zip_path: Path, out_dir: Path) -> None:
    out_root = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            target = (out_dir / member.filename).resolve()
            if out_root not in target.parents and target != out_root:
                raise RuntimeError(f"Unsafe path in archive: {member.filename}")
        z.extractall(out_dir)


def make_sub_images(src: Path, dst: Path, size: int = 480, step: int = 240, min_size: int = 240) -> int:
    """Cut each big image into overlapping size x size PNG crops for fast loading."""
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    files = sorted(src.glob("*.png"))
    for path in tqdm(files, desc="cropping sub-images"):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        ys = list(range(0, max(h - size, 0) + 1, step))
        xs = list(range(0, max(w - size, 0) + 1, step))
        if ys[-1] + size < h:
            ys.append(h - size)
        if xs[-1] + size < w:
            xs.append(w - size)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                crop = img.crop((x, y, min(x + size, w), min(y + size, h)))
                if min(crop.size) < min_size:
                    continue
                crop.save(dst / f"{path.stem}_{i:02d}_{j:02d}.png")
                count += 1
    return count


def prepare_div2k(root: str | Path = "data", keep_zips: bool = False) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for split, name in ARCHIVES.items():
        folder = root / name.replace(".zip", "")
        if folder.is_dir() and any(folder.glob("*.png")):
            print(f"[skip] {folder} already extracted")
        else:
            zip_path = root / name
            if not zip_path.exists():
                download_file(BASE_URL + name, zip_path)
            print(f"extracting {zip_path.name} ...")
            _safe_extract(zip_path, root)
            if not keep_zips:
                zip_path.unlink(missing_ok=True)

    sub = root / "DIV2K_train_HR_sub"
    if sub.is_dir() and any(sub.glob("*.png")):
        print(f"[skip] {sub} already exists")
    else:
        n = make_sub_images(root / "DIV2K_train_HR", sub)
        print(f"wrote {n} sub-images to {sub}")
    print("Dataset ready.")
