"""Pre-extract 2D axial slices from BraTS volumes to small .npy files.

Each patient's volumes are loaded once, z-score normalized, center-cropped, and
every tumor-containing slice is saved as two small .npy files:

    slices/BraTS2021_00000_z080.npy       (4, 128, 128) float32
    slices/BraTS2021_00000_z080_seg.npy   (128, 128)   uint8 (labels {0,1,2,3})

This converts the I/O-heavy per-sample pipeline (load 300 MB NIfTI bundle per
batch) into a tiny per-sample read (~130 KB), unlocking the GPU.

Usage:
    python scripts/preprocess.py
    python scripts/preprocess.py --img-size 128 --min-tumor 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make `src/` importable when running this script directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tqdm import tqdm

from src.config import CFG
from src.dataset import (_center_crop_2d, _load_nii, _remap_labels, _zscore,
                         discover_patients)


def process_patient(pdir: Path, out_dir: Path, img_size: int,
                    min_tumor: int, modalities: tuple) -> int:
    """Save every tumor-containing slice for a patient. Returns slices saved.

    Volumes are (H, W, D). We iterate along D (axial axis), extract a 2D
    slice (4, H, W) or (H, W), then center-crop H, W to img_size.
    """
    mods = []
    for m in modalities:
        v = _zscore(_load_nii(pdir / f"{pdir.name}_{m}.nii.gz"))  # (H, W, D)
        mods.append(v)
    seg = _remap_labels(_load_nii(pdir / f"{pdir.name}_seg.nii.gz"))  # (H, W, D)

    image_vol = np.stack(mods, axis=0).astype(np.float32)   # (4, H, W, D)
    depth = image_vol.shape[3]

    n_saved = 0
    for z in range(depth):
        seg_slice_full = seg[:, :, z]                       # (H, W)
        if (seg_slice_full > 0).sum() < min_tumor:
            continue

        img_slice = _center_crop_2d(
            image_vol[:, :, :, z], img_size                 # (4, H, W) -> (4, S, S)
        ).astype(np.float32)
        seg_slice = _center_crop_2d(
            seg_slice_full, img_size                        # (H, W) -> (S, S)
        ).astype(np.uint8)

        # Defensive: make sure shapes are exactly what we expect
        assert img_slice.shape == (4, img_size, img_size), img_slice.shape
        assert seg_slice.shape == (img_size, img_size), seg_slice.shape

        base = out_dir / f"{pdir.name}_z{z:03d}"
        np.save(f"{base}.npy", img_slice)
        np.save(f"{base}_seg.npy", seg_slice)
        n_saved += 1

    return n_saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=CFG.data_root)
    parser.add_argument("--out", type=Path,
                        default=Path("D:/deep project/data/slices"))
    parser.add_argument("--img-size", type=int, default=CFG.img_size)
    parser.add_argument("--min-tumor", type=int, default=CFG.min_tumor_pixels)
    parser.add_argument("--limit", type=int, default=None,
                        help="process only the first N patients")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    patients = discover_patients(args.data_root, limit=args.limit)
    print(f"[info] {len(patients)} patients to process")
    print(f"[info] output  -> {args.out}")
    print(f"[info] crop    = {args.img_size}x{args.img_size}, min tumor = {args.min_tumor}")

    total_slices = 0
    for p in tqdm(patients, desc="preprocess"):
        total_slices += process_patient(
            p, args.out, args.img_size, args.min_tumor, CFG.modalities,
        )

    n_files = sum(1 for _ in args.out.glob("*.npy"))
    total_mb = sum(p.stat().st_size for p in args.out.glob("*.npy")) / 1e6
    print(f"[done] {total_slices} tumor slices ({n_files} .npy files, {total_mb:.0f} MB)")
    print("       next: python -m src.train")


if __name__ == "__main__":
    main()
