"""Global configuration for the BraTS2021 U-Net pipeline."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


@dataclass
class Config:
    # ----- Paths -----
    project_root: Path = Path(__file__).resolve().parents[1]
    data_root: Path = Path("D:/deep project/data/BraTS2021_Training_Data")
    output_dir: Path = field(init=False)
    ckpt_dir: Path = field(init=False)
    fig_dir: Path = field(init=False)

    # ----- Dataset -----
    modalities: tuple = ("flair", "t1", "t1ce", "t2")
    num_patients: int = 600          # subset of 1251
    val_split: float = 0.2
    img_size: int = 192              # H = W (crop / resize)
    min_tumor_pixels: int = 100      # keep slices with at least this many tumor voxels

    # ----- Model -----
    in_channels: int = 4             # 4 MRI modalities
    num_classes: int = 4             # {bg, NCR/NET, ED, ET}  (label 4 -> 3)
    base_channels: int = 32

    # ----- Training -----
    batch_size: int = 16
    num_workers: int = 4
    epochs: int = 60
    lr: float = 1.5e-3
    weight_decay: float = 1e-5
    amp: bool = True                 # mixed precision
    early_stop_patience: int = 10

    # ----- Misc -----
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        self.output_dir = self.project_root / "outputs"
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.fig_dir = self.output_dir / "figures"
        for p in (self.output_dir, self.ckpt_dir, self.fig_dir):
            p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


CFG = Config()
