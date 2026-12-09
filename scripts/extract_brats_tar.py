"""Extract the BraTS2021 tar archive, optionally limiting to the first N patients.

The Kaggle 'brats-2021-task1' dataset ships as 'BraTS2021_Training_Data.tar' with
entries like:

    ./BraTS2021_00000/BraTS2021_00000_flair.nii.gz
    ./BraTS2021_00000/BraTS2021_00000_seg.nii.gz
    ...
    ./BraTS2021_01250/BraTS2021_01250_t2.nii.gz

We extract only the first N patient directories (sorted by name) to save disk.

Usage:
    python scripts/extract_brats_tar.py
    python scripts/extract_brats_tar.py --limit 300
    python scripts/extract_brats_tar.py --tar "d:/deep project/BraTS2021_Training_Data.tar" --limit 300
"""
from __future__ import annotations

import argparse
import re
import tarfile
from pathlib import Path

PATIENT_RE = re.compile(r"^\./(BraTS2021_\d+)(/|$)")


def _patient_of(name: str) -> str | None:
    m = PATIENT_RE.match(name)
    return m.group(1) if m else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar", type=Path,
                        default=Path("D:/deep project/BraTS2021_Training_Data.tar"))
    parser.add_argument("--out", type=Path,
                        default=Path("D:/deep project/data/BraTS2021_Training_Data"))
    parser.add_argument("--limit", type=int, default=300,
                        help="extract only the first N patients (default 300)")
    args = parser.parse_args()

    if not args.tar.exists():
        raise FileNotFoundError(args.tar)
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[info] indexing {args.tar} ...")
    with tarfile.open(args.tar) as tf:
        members = tf.getmembers()
        print(f"[info] {len(members)} entries in tar")

        # Collect unique patient ids, sorted
        patients = sorted({p for p in (_patient_of(m.name) for m in members) if p})
        print(f"[info] {len(patients)} patients in tar")

        keep = set(patients[: args.limit])
        print(f"[info] will extract {len(keep)} patients to {args.out}")

        # Filter members: only those belonging to a kept patient
        to_extract = []
        for m in members:
            pid = _patient_of(m.name)
            if pid in keep and m.isfile():
                # Strip leading "./" so files land directly under args.out/<patient>/
                m.name = m.name.lstrip("./")
                to_extract.append(m)

        print(f"[info] extracting {len(to_extract)} files ...")
        # Extract in batches with progress
        from tqdm import tqdm
        for m in tqdm(to_extract, desc="extract"):
            tf.extract(m, path=args.out, set_attrs=False)

    # Quick stats
    extracted = sorted(p for p in args.out.iterdir() if p.is_dir())
    print(f"[done] {len(extracted)} patient dirs at {args.out}")
    if extracted:
        sample = extracted[0]
        files = sorted(p.name for p in sample.iterdir())
        print(f"       sample {sample.name}: {files}")


if __name__ == "__main__":
    main()
