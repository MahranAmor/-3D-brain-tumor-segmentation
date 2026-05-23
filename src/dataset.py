"""BraTS2021 dataset loader.

Each patient directory looks like:
    BraTS2021_00000/
        BraTS2021_00000_flair.nii.gz
        BraTS2021_00000_t1.nii.gz
        BraTS2021_00000_t1ce.nii.gz
        BraTS2021_00000_t2.nii.gz
        BraTS2021_00000_seg.nii.gz

We build a 2D slice index over selected patients, keeping only axial slices that
contain enough tumor voxels. Each sample returns a (4, H, W) image tensor and a
(H, W) long mask tensor with classes {0, 1, 2, 3} (label 4 remapped to 3).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import CFG


# ----------------------------- helpers ---------------------------------------

def _load_nii(path: Path) -> np.ndarray:
    """Load a .nii / .nii.gz volume as float32 numpy array."""
    return np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)


def _zscore(volume: np.ndarray) -> np.ndarray:
    """Per-volume z-score using only non-zero (brain) voxels."""
    mask = volume > 0
    if mask.sum() == 0:
        return volume
    mean = volume[mask].mean()
    std = volume[mask].std() + 1e-8
    out = (volume - mean) / std
    out[~mask] = 0.0
    return out


def _center_crop_2d(arr: np.ndarray, size: int) -> np.ndarray:
    """Center-crop the last two dims to (size, size)."""
    h, w = arr.shape[-2:]
    top = max((h - size) // 2, 0)
    left = max((w - size) // 2, 0)
    return arr[..., top:top + size, left:left + size]


def _remap_labels(seg: np.ndarray) -> np.ndarray:
    """BraTS labels {0,1,2,4} -> contiguous {0,1,2,3}."""
    seg = seg.astype(np.int64)
    seg[seg == 4] = 3
    return seg


# ----------------------------- index builder ---------------------------------

def discover_patients(data_root: Path, limit: int | None = None) -> List[Path]:
    """Return sorted list of patient directories."""
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")
    patients = sorted(p for p in data_root.iterdir() if p.is_dir())
    return patients[:limit] if limit else patients


def build_slice_index(
    patients: List[Path],
    min_tumor_pixels: int = 100,
) -> List[Tuple[Path, int]]:
    """Walk each patient's seg volume and collect (patient_dir, slice_idx) pairs
    whose mask has >= min_tumor_pixels non-zero voxels."""
    index: List[Tuple[Path, int]] = []
    for pdir in patients:
        seg_path = pdir / f"{pdir.name}_seg.nii.gz"
        if not seg_path.exists():
            continue
        seg = _load_nii(seg_path)               # (H, W, D)
        for z in range(seg.shape[2]):
            if (seg[:, :, z] > 0).sum() >= min_tumor_pixels:
                index.append((pdir, z))
    return index


# ----------------------------- dataset ---------------------------------------

class BraTSDataset(Dataset):
    """2D axial-slice dataset over a fixed list of (patient, slice) pairs."""

    def __init__(
        self,
        slice_index: List[Tuple[Path, int]],
        img_size: int = 128,
        modalities: tuple = ("flair", "t1", "t1ce", "t2"),
        augment: bool = False,
    ):
        self.index = slice_index
        self.img_size = img_size
        self.modalities = modalities
        self.augment = augment
        self._cache: dict[Path, np.ndarray] = {}   # tiny LRU for current patient

    def __len__(self) -> int:
        return len(self.index)

    def _load_patient(self, pdir: Path) -> np.ndarray:
        """Load and normalize all modalities + seg for a patient. Cached."""
        if pdir in self._cache:
            return self._cache[pdir]
        mods = []
        for m in self.modalities:
            vol = _load_nii(pdir / f"{pdir.name}_{m}.nii.gz")
            mods.append(_zscore(vol))
        seg = _load_nii(pdir / f"{pdir.name}_seg.nii.gz")
        stacked = np.stack(mods + [seg], axis=0)   # (5, H, W, D)
        # Keep cache tiny - drop previous entries
        self._cache.clear()
        self._cache[pdir] = stacked
        return stacked

    def __getitem__(self, idx: int):
        pdir, z = self.index[idx]
        vol = self._load_patient(pdir)               # (5, H, W, D)
        slc = vol[:, :, :, z]                        # (5, H, W)
        slc = _center_crop_2d(slc, self.img_size)    # (5, S, S)

        image = slc[:4].astype(np.float32)           # (4, S, S)
        mask = _remap_labels(slc[4])                 # (S, S)

        if self.augment:
            image, mask = self._augment(image, mask)

        return (
            torch.from_numpy(image),
            torch.from_numpy(mask).long(),
        )

    @staticmethod
    def _augment(image: np.ndarray, mask: np.ndarray):
        """Light flips / 90-degree rotations — symmetric for image and mask."""
        if np.random.rand() < 0.5:
            image = image[:, :, ::-1].copy()
            mask = mask[:, ::-1].copy()
        if np.random.rand() < 0.5:
            image = image[:, ::-1, :].copy()
            mask = mask[::-1, :].copy()
        k = np.random.randint(4)
        if k:
            image = np.rot90(image, k=k, axes=(1, 2)).copy()
            mask = np.rot90(mask, k=k).copy()
        return image, mask


# ----------------------------- split utility ---------------------------------

def train_val_split(
    slice_index: List[Tuple[Path, int]],
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[list, list]:
    """Patient-level split (no leakage between train and val)."""
    rng = np.random.default_rng(seed)
    patients = sorted({pdir for pdir, _ in slice_index})
    rng.shuffle(patients)
    n_val = int(len(patients) * val_split)
    val_set = set(patients[:n_val])
    train_idx = [s for s in slice_index if s[0] not in val_set]
    val_idx = [s for s in slice_index if s[0] in val_set]
    return train_idx, val_idx


# ----------------------------- fast .npy dataset -----------------------------

class BraTSSliceDataset(Dataset):
    """Fast slice-based dataset that loads pre-extracted .npy files.

    Each sample is a small (~130 KB) read instead of a 300 MB NIfTI bundle.
    Run scripts/preprocess.py once to generate the .npy cache.
    """

    def __init__(self, npy_paths: List[Path], augment: bool = False):
        self.npy_paths = npy_paths
        self.augment = augment

    def __len__(self) -> int:
        return len(self.npy_paths)

    def __getitem__(self, idx: int):
        img_path = self.npy_paths[idx]
        seg_path = img_path.with_name(img_path.stem + "_seg.npy")
        image = np.load(img_path)            # (4, S, S) float32
        mask = np.load(seg_path).astype(np.int64)   # (S, S)
        if self.augment:
            image, mask = BraTSDataset._augment(image, mask)
        return (
            torch.from_numpy(image),
            torch.from_numpy(mask).long(),
        )


def discover_slices(slices_dir: Path) -> List[Path]:
    """Return list of image .npy paths (those NOT ending in _seg.npy), sorted."""
    return sorted(p for p in slices_dir.glob("*.npy")
                  if not p.stem.endswith("_seg"))


def slice_patient_id(path: Path) -> str:
    """Extract 'BraTS2021_00000' from 'BraTS2021_00000_z080.npy' for split."""
    return "_".join(path.stem.split("_")[:2])


def train_val_split_slices(npy_paths: List[Path], val_split: float, seed: int):
    rng = np.random.default_rng(seed)
    patients = sorted({slice_patient_id(p) for p in npy_paths})
    rng.shuffle(patients)
    n_val = int(len(patients) * val_split)
    val_set = set(patients[:n_val])
    train = [p for p in npy_paths if slice_patient_id(p) not in val_set]
    val = [p for p in npy_paths if slice_patient_id(p) in val_set]
    return train, val


def build_dataloaders(cfg=CFG):
    """Returns (train_loader, val_loader). Uses pre-extracted .npy slices if
    available (much faster); falls back to on-the-fly NIfTI loading otherwise."""
    from torch.utils.data import DataLoader

    slices_dir = Path("D:/deep project/data/slices")
    use_npy = slices_dir.exists() and any(slices_dir.glob("*.npy"))

    if use_npy:
        print(f"[dataset] using pre-extracted slices at {slices_dir}")
        all_paths = discover_slices(slices_dir)
        train_paths, val_paths = train_val_split_slices(
            all_paths, cfg.val_split, cfg.seed)
        train_ds = BraTSSliceDataset(train_paths, augment=True)
        val_ds = BraTSSliceDataset(val_paths, augment=False)
    else:
        print("[dataset] WARNING: no pre-extracted slices found; falling back to "
              "slow on-the-fly NIfTI loading. Run scripts/preprocess.py first.")
        patients = discover_patients(cfg.data_root, limit=cfg.num_patients)
        index = build_slice_index(patients, min_tumor_pixels=cfg.min_tumor_pixels)
        train_idx, val_idx = train_val_split(index, cfg.val_split, cfg.seed)
        train_ds = BraTSDataset(train_idx, cfg.img_size, cfg.modalities, augment=True)
        val_ds = BraTSDataset(val_idx, cfg.img_size, cfg.modalities, augment=False)

    print(f"[dataset] train = {len(train_ds)}  val = {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )
    return train_loader, val_loader
