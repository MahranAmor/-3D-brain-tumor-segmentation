"""Pre-extract resized 3D volumes for the 3D U-Net.

Each patient produces two files at D:/deep project/data/volumes/:
    BraTS2021_00000.npy      (4, D, H, W) float32  (default 128 x 128 x 96)
    BraTS2021_00000_seg.npy  (D, H, W)    uint8

We z-score each modality, center-crop H/W to 128, then resize the depth axis
from 155 to 96 via nearest-neighbor / area average so a 3D U-Net at base=16
fits a single sample in 6 GB VRAM.

Usage:
    python scripts/preprocess3d.py
    python scripts/preprocess3d.py --limit 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.config import CFG
from src.dataset import (_center_crop_2d, _load_nii, _remap_labels, _zscore,
                         discover_patients)
from src.dataset3d import PATCH_D, PATCH_HW


def _resize_depth(vol: np.ndarray, target_d: int, mode: str) -> np.ndarray:
    """vol: (..., D, H, W). Interpolate along the depth axis."""
    t = torch.from_numpy(vol).unsqueeze(0).float()        # (1, ..., D, H, W)
    # collapse leading dims into batch * channels
    if t.ndim == 5:                                       # (1, C, D, H, W)
        pass
    elif t.ndim == 4:                                     # (1, D, H, W)
        t = t.unsqueeze(1)                                # (1, 1, D, H, W)
    else:
        raise ValueError(f"bad shape {vol.shape}")

    out = F.interpolate(t, size=(target_d, t.size(3), t.size(4)),
                        mode=mode, align_corners=False if mode != "nearest" else None)
    out = out.squeeze(0)
    if vol.ndim == 3:
        out = out.squeeze(0)
    return out.numpy()


def process_patient(pdir: Path, out_dir: Path, patch_hw: int, patch_d: int) -> None:
    pid = pdir.name
    mods = []
    for m in CFG.modalities:
        v = _zscore(_load_nii(pdir / f"{pid}_{m}.nii.gz"))   # (H, W, D)
        mods.append(v)
    seg = _remap_labels(_load_nii(pdir / f"{pid}_seg.nii.gz"))  # (H, W, D)

    # Transpose to (D, H, W) so depth is first (required by torch interpolate)
    image_vol = np.stack(mods, axis=0).transpose(0, 3, 1, 2)      # (4, D, H, W)
    seg_vol = seg.transpose(2, 0, 1)                              # (D, H, W)

    # Center-crop H and W
    image_vol = np.stack(
        [_center_crop_2d(image_vol[:, z, :, :], patch_hw) for z in range(image_vol.shape[1])],
        axis=1,
    )                                                             # (4, D, S, S)
    seg_vol = np.stack(
        [_center_crop_2d(seg_vol[z], patch_hw) for z in range(seg_vol.shape[0])],
        axis=0,
    )                                                             # (D, S, S)

    # Resize depth
    image_vol = _resize_depth(image_vol, patch_d, mode="trilinear")  # (4, D', S, S)
    seg_vol = _resize_depth(seg_vol.astype(np.float32), patch_d, mode="nearest").astype(np.uint8)

    assert image_vol.shape == (4, patch_d, patch_hw, patch_hw), image_vol.shape
    assert seg_vol.shape == (patch_d, patch_hw, patch_hw), seg_vol.shape

    np.save(out_dir / f"{pid}.npy", image_vol.astype(np.float32))
    np.save(out_dir / f"{pid}_seg.npy", seg_vol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=CFG.data_root)
    parser.add_argument("--out", type=Path,
                        default=Path("D:/deep project/data/volumes"))
    parser.add_argument("--patch-hw", type=int, default=PATCH_HW)
    parser.add_argument("--patch-d", type=int, default=PATCH_D)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    patients = discover_patients(args.data_root, limit=args.limit)
    print(f"[info] {len(patients)} patients -> {args.out}")
    print(f"[info] patch = {args.patch_d} x {args.patch_hw} x {args.patch_hw}")

    for p in tqdm(patients, desc="vol-preprocess"):
        process_patient(p, args.out, args.patch_hw, args.patch_d)

    n = sum(1 for _ in args.out.glob("BraTS2021_*.npy") if not _.stem.endswith("_seg"))
    total_mb = sum(f.stat().st_size for f in args.out.glob("*.npy")) / 1e6
    print(f"[done] {n} volumes ({total_mb:.0f} MB)")
    print("       next: python -m src.train3d")


if __name__ == "__main__":
    main()
