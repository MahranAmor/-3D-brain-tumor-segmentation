"""End-to-end smoke test.

Run from project root:
    python -m src.smoke_test

Verifies that:
  1. The data directory is reachable.
  2. A patient's 4 modalities + segmentation load with matching shapes.
  3. The slice index builder finds at least one tumor-containing slice.
  4. The Dataset returns correctly shaped tensors.
  5. The U-Net runs a forward + backward pass on a tiny batch.
  6. A sample visualization is written to outputs/figures/.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from .config import CFG, set_seed
from .dataset import (BraTSDataset, _load_nii, build_slice_index,
                      discover_patients)
from .losses import DiceCELoss
from .model import UNet
from .visualize import plot_patient_slice


def _ok(msg: str):
    print(f"  [OK]   {msg}")


def _fail(msg: str):
    print(f"  [FAIL] {msg}")


def step_data_root() -> bool:
    print("\n[1] checking data root ...")
    if not CFG.data_root.exists():
        _fail(f"data root not found: {CFG.data_root}")
        print("       -> edit `data_root` in src/config.py to point at your BraTS folder")
        return False
    _ok(f"data root = {CFG.data_root}")
    return True


def step_patient_load(patients) -> bool:
    print("\n[2] loading one patient ...")
    p = patients[0]
    shapes = {}
    try:
        for m in CFG.modalities:
            shapes[m] = _load_nii(p / f"{p.name}_{m}.nii.gz").shape
        shapes["seg"] = _load_nii(p / f"{p.name}_seg.nii.gz").shape
    except Exception as e:
        _fail(f"could not load {p.name}: {e}")
        return False
    base = shapes[CFG.modalities[0]]
    if not all(s == base for s in shapes.values()):
        _fail(f"shape mismatch across modalities: {shapes}")
        return False
    _ok(f"{p.name}: all volumes shape {base}")
    return True


def step_slice_index(patients) -> list:
    print("\n[3] building slice index over 3 patients ...")
    idx = build_slice_index(patients[:3], min_tumor_pixels=CFG.min_tumor_pixels)
    if not idx:
        _fail("no tumor-containing slices found (try lowering min_tumor_pixels)")
        return []
    _ok(f"found {len(idx)} tumor slices across 3 patients")
    return idx


def step_dataset(idx) -> bool:
    print("\n[4] sampling from BraTSDataset ...")
    ds = BraTSDataset(idx, img_size=CFG.img_size, modalities=CFG.modalities, augment=True)
    image, mask = ds[0]
    if image.shape != (4, CFG.img_size, CFG.img_size):
        _fail(f"image shape {image.shape} != (4, {CFG.img_size}, {CFG.img_size})")
        return False
    if mask.shape != (CFG.img_size, CFG.img_size):
        _fail(f"mask shape {mask.shape} != ({CFG.img_size}, {CFG.img_size})")
        return False
    if mask.dtype != torch.long:
        _fail(f"mask dtype {mask.dtype} != torch.long")
        return False
    unique = torch.unique(mask).tolist()
    if any(u not in (0, 1, 2, 3) for u in unique):
        _fail(f"unexpected labels in mask: {unique}")
        return False
    _ok(f"image {tuple(image.shape)}  mask {tuple(mask.shape)}  labels {unique}")
    return True


def step_forward_backward() -> bool:
    print("\n[5] U-Net forward + backward pass ...")
    device = torch.device(CFG.device)
    model = UNet(CFG.in_channels, CFG.num_classes, CFG.base_channels).to(device)
    criterion = DiceCELoss(CFG.num_classes)

    x = torch.randn(2, 4, CFG.img_size, CFG.img_size, device=device)
    y = torch.randint(0, CFG.num_classes, (2, CFG.img_size, CFG.img_size), device=device)

    logits = model(x)
    if logits.shape != (2, CFG.num_classes, CFG.img_size, CFG.img_size):
        _fail(f"logits shape {logits.shape} unexpected")
        return False

    loss = criterion(logits, y)
    loss.backward()
    if not torch.isfinite(loss):
        _fail(f"non-finite loss: {loss.item()}")
        return False

    n_params = sum(p.numel() for p in model.parameters())
    _ok(f"logits {tuple(logits.shape)}  loss {loss.item():.4f}  params {n_params:,}")
    return True


def step_visualize(patients) -> bool:
    print("\n[6] writing a sample visualization ...")
    try:
        out = CFG.fig_dir / "smoke_test_patient0.png"
        plot_patient_slice(patients[0], save_to=out)
        _ok(f"wrote {out}")
        return True
    except Exception as e:
        _fail(f"visualization failed: {e}")
        traceback.print_exc()
        return False


def main() -> int:
    set_seed(CFG.seed)
    print(f"[smoke] device = {CFG.device}")

    if not step_data_root():
        return 1

    patients = discover_patients(CFG.data_root, limit=5)
    if not patients:
        _fail("no patient directories under data_root")
        return 1
    print(f"[info] {len(patients)} patient dirs (limited to 5 for the smoke test)")

    if not step_patient_load(patients):
        return 1
    idx = step_slice_index(patients)
    if not idx:
        return 1
    if not step_dataset(idx):
        return 1
    if not step_forward_backward():
        return 1
    if not step_visualize(patients):
        return 1

    print("\n[smoke] all checks passed [OK]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
