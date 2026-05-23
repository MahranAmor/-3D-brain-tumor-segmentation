"""Download the BraTS2021 dataset from Kaggle.

Prerequisites
-------------
1. Create a free Kaggle account at https://www.kaggle.com/account
2. Go to Account -> "Create New API Token" -> downloads `kaggle.json`
3. Place the file at:  C:/Users/GIGABYTE/.kaggle/kaggle.json
4. Accept the dataset's terms by visiting the dataset page in your browser:
       https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1

Usage
-----
    python scripts/download_brats.py
    python scripts/download_brats.py --limit 300   # only keep first 300 patients

The full dataset is ~12 GB. With --limit, the script downloads everything (Kaggle
doesn't support partial downloads), then deletes patient folders beyond the limit
to save disk space.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

DATASET = "dschettler8845/brats-2021-task1"
DEFAULT_DEST = Path("D:/deep project/data")
KAGGLE_JSON = Path("C:/Users/GIGABYTE/.kaggle/kaggle.json")


def _check_credentials() -> bool:
    if not KAGGLE_JSON.exists():
        print(f"[ERR] {KAGGLE_JSON} not found.")
        print("      1. Sign in at https://www.kaggle.com")
        print("      2. Account -> 'Create New API Token' (downloads kaggle.json)")
        print(f"      3. Move that file to {KAGGLE_JSON}")
        return False
    # Tighten permissions (Kaggle CLI warns otherwise)
    try:
        os.chmod(KAGGLE_JSON, 0o600)
    except Exception:
        pass
    return True


def _kaggle_download(dest: Path):
    """Use the kaggle Python API rather than shelling out so errors surface clearly."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[info] downloading {DATASET} to {dest} (this is ~12 GB) ...")
    api.dataset_download_files(DATASET, path=str(dest), quiet=False, unzip=False)


def _find_zip(dest: Path) -> Path:
    zips = list(dest.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"no .zip found in {dest}")
    return max(zips, key=lambda p: p.stat().st_size)


def _extract(zip_path: Path, dest: Path):
    print(f"[info] extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    print(f"[info] extracted to {dest}")


def _trim_patients(root: Path, limit: int):
    """Keep only the first `limit` patient directories (sorted)."""
    patients = sorted(p for p in root.iterdir() if p.is_dir())
    if len(patients) <= limit:
        print(f"[info] dataset has {len(patients)} patients, below limit; nothing to trim")
        return
    drop = patients[limit:]
    print(f"[info] trimming to first {limit} patients (deleting {len(drop)} dirs)...")
    for p in drop:
        shutil.rmtree(p, ignore_errors=True)


def _locate_training_root(dest: Path) -> Path:
    """Find the folder containing 'BraTS2021_*' patient directories."""
    for parent in [dest, *dest.iterdir()]:
        if not parent.is_dir():
            continue
        # Look one level down too
        candidates = list(parent.glob("BraTS2021_*"))
        if candidates:
            return parent
    raise FileNotFoundError(f"could not find BraTS2021_* patient dirs under {dest}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help="destination directory (default: D:/deep project/data)")
    parser.add_argument("--limit", type=int, default=None,
                        help="keep only the first N patients after extraction")
    parser.add_argument("--skip-download", action="store_true",
                        help="skip download; just extract / trim what's already there")
    args = parser.parse_args()

    if not _check_credentials():
        sys.exit(1)

    if not args.skip_download:
        _kaggle_download(args.dest)

    zip_path = _find_zip(args.dest)
    _extract(zip_path, args.dest)

    training_root = _locate_training_root(args.dest)
    print(f"[info] patient root = {training_root}")

    # Standardize layout so it matches CFG.data_root expectations
    target = args.dest / "BraTS2021_Training_Data"
    if training_root != target:
        print(f"[info] moving {training_root} -> {target}")
        if target.exists():
            shutil.rmtree(target)
        training_root.rename(target)

    if args.limit:
        _trim_patients(target, args.limit)

    n = sum(1 for p in target.iterdir() if p.is_dir())
    print(f"[done] {n} patients ready at {target}")
    print("       next: python -m src.smoke_test")


if __name__ == "__main__":
    main()
