"""3D volumetric dataset for BraTS.

We pre-extract each patient's volume to two .npy files (image + mask) at a
fixed patch size (default 128 x 128 x 96) so training is I/O-light.

Run scripts/preprocess3d.py once before using this dataset.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import CFG


PATCH_HW = 128
PATCH_D = 96


def patient_npy_path(patient_dir: Path) -> Path:
    return Path("D:/deep project/data/volumes") / f"{patient_dir.name}.npy"


def patient_seg_path(patient_dir: Path) -> Path:
    return Path("D:/deep project/data/volumes") / f"{patient_dir.name}_seg.npy"


class BraTSVolumeDataset(Dataset):
    """Returns (4, D, H, W) image and (D, H, W) mask per patient."""

    def __init__(self, patient_ids: List[str], augment: bool = False):
        self.vol_dir = Path("D:/deep project/data/volumes")
        self.patient_ids = patient_ids
        self.augment = augment

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, idx: int):
        pid = self.patient_ids[idx]
        image = np.load(self.vol_dir / f"{pid}.npy")          # (4, D, H, W)
        mask = np.load(self.vol_dir / f"{pid}_seg.npy")       # (D, H, W)

        if self.augment:
            image, mask = self._augment(image, mask)

        return (
            torch.from_numpy(image.astype(np.float32)),
            torch.from_numpy(mask.astype(np.int64)),
        )

    @staticmethod
    def _augment(image: np.ndarray, mask: np.ndarray):
        # Random axis flips
        for ax_img, ax_msk in [(2, 1), (3, 2)]:   # H and W axes
            if np.random.rand() < 0.5:
                image = np.flip(image, axis=ax_img).copy()
                mask = np.flip(mask, axis=ax_msk).copy()
        return image, mask


def discover_volume_patients(vol_dir: Path) -> List[str]:
    """Return sorted list of patient IDs that have both image and seg .npy files."""
    ids = sorted({p.stem for p in vol_dir.glob("BraTS2021_*.npy")
                  if not p.stem.endswith("_seg")})
    # Keep only those with a matching seg
    return [pid for pid in ids if (vol_dir / f"{pid}_seg.npy").exists()]


def train_val_split_volumes(patient_ids: List[str], val_split: float, seed: int):
    rng = np.random.default_rng(seed)
    ids = list(patient_ids)
    rng.shuffle(ids)
    n_val = int(len(ids) * val_split)
    val = sorted(ids[:n_val])
    train = sorted(ids[n_val:])
    return train, val


def build_volume_dataloaders(cfg=CFG, batch_size: int = 1):
    """Returns (train_loader, val_loader) over 3D volumes."""
    from torch.utils.data import DataLoader

    vol_dir = Path("D:/deep project/data/volumes")
    ids = discover_volume_patients(vol_dir)
    if not ids:
        raise FileNotFoundError(
            f"No volumes found at {vol_dir}. Run scripts/preprocess3d.py first.")

    train_ids, val_ids = train_val_split_volumes(ids, cfg.val_split, cfg.seed)
    train_ds = BraTSVolumeDataset(train_ids, augment=True)
    val_ds = BraTSVolumeDataset(val_ids, augment=False)
    print(f"[dataset3d] train = {len(train_ds)}  val = {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True,
                              drop_last=True,
                              persistent_workers=cfg.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True,
                            persistent_workers=cfg.num_workers > 0)
    return train_loader, val_loader
