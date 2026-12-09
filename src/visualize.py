"""Visualization helpers — modalities, ground-truth masks, predictions."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import CFG
from .dataset import _center_crop_2d, _load_nii, _remap_labels, _zscore


# Colormap for the 4 BraTS classes (after remap): bg, NCR/NET, ED, ET
_CMAP = np.array([
    [0, 0, 0, 0],          # background - transparent
    [1, 0, 0, 0.7],        # NCR / NET  - red
    [0, 1, 0, 0.7],        # ED         - green
    [0, 0, 1, 0.7],        # ET         - blue
])


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Map an integer mask (H, W) to an (H, W, 4) RGBA image."""
    return _CMAP[mask]


def plot_patient_slice(patient_dir: Path, slice_idx: int | None = None,
                       size: int = 128, save_to: Path | None = None):
    """Show the 4 modalities + segmentation for a single axial slice."""
    mods = ("flair", "t1", "t1ce", "t2")
    images = [_zscore(_load_nii(patient_dir / f"{patient_dir.name}_{m}.nii.gz"))
              for m in mods]
    seg = _remap_labels(_load_nii(patient_dir / f"{patient_dir.name}_seg.nii.gz"))

    if slice_idx is None:
        # pick slice with the most tumor
        tumor_per_slice = (seg > 0).sum(axis=(0, 1))
        slice_idx = int(np.argmax(tumor_per_slice))

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, img, name in zip(axes[:4], images, mods):
        slc = _center_crop_2d(img[:, :, slice_idx], size)
        ax.imshow(slc, cmap="gray")
        ax.set_title(name.upper()); ax.axis("off")

    mask_slc = _center_crop_2d(seg[:, :, slice_idx], size)
    axes[4].imshow(_center_crop_2d(images[0][:, :, slice_idx], size), cmap="gray")
    axes[4].imshow(colorize_mask(mask_slc))
    axes[4].set_title(f"seg (z={slice_idx})"); axes[4].axis("off")

    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=120, bbox_inches="tight")
    return fig


def plot_prediction(image: torch.Tensor, target: torch.Tensor, pred: torch.Tensor,
                    save_to: Path | None = None):
    """Compare ground truth vs prediction. Inputs are CPU tensors.

    image  : (4, H, W)
    target : (H, W) long
    pred   : (H, W) long
    """
    flair = image[0].numpy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(flair, cmap="gray"); axes[0].set_title("FLAIR"); axes[0].axis("off")

    axes[1].imshow(flair, cmap="gray")
    axes[1].imshow(colorize_mask(target.numpy()))
    axes[1].set_title("Ground truth"); axes[1].axis("off")

    axes[2].imshow(flair, cmap="gray")
    axes[2].imshow(colorize_mask(pred.numpy()))
    axes[2].set_title("Prediction"); axes[2].axis("off")

    plt.tight_layout()
    if save_to:
        plt.savefig(save_to, dpi=120, bbox_inches="tight")
    return fig


@torch.no_grad()
def visualize_checkpoint(ckpt_path: Path, val_loader, device: str, n: int = 4,
                         save_dir: Path | None = None):
    """Load a checkpoint and dump n prediction figures from the val loader."""
    from .model import UNet

    save_dir = save_dir or CFG.fig_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location=device)
    model = UNet(CFG.in_channels, CFG.num_classes, CFG.base_channels).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    saved = 0
    for x, y in val_loader:
        x = x.to(device); y = y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        for b in range(x.size(0)):
            out = save_dir / f"pred_{saved:03d}.png"
            plot_prediction(x[b].cpu(), y[b].cpu(), pred[b].cpu(), save_to=out)
            plt.close("all")
            saved += 1
            if saved >= n:
                return
