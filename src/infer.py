"""Inference for a single patient with a trained checkpoint.

Usage:
    python -m src.infer --patient BraTS2021_00000
    python -m src.infer --patient BraTS2021_00000 --ckpt outputs/checkpoints/unet_best.pt

Produces:
  * 3D prediction volume saved as .npy (and optionally .nii.gz)
  * Per-region Dice (WT/TC/ET) vs ground truth if seg is available
  * A montage of mid-tumor slices with prediction overlay
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

from .config import CFG
from .dataset import _center_crop_2d, _load_nii, _remap_labels, _zscore
from .metrics import dice_score
from .model import UNet
from .visualize import colorize_mask


def _build_input_volume(patient_dir: Path, size: int) -> np.ndarray:
    """Returns a (4, S, S, D) volume where S=size: each axial slice cropped to size x size."""
    mods = []
    for m in CFG.modalities:
        v = _zscore(_load_nii(patient_dir / f"{patient_dir.name}_{m}.nii.gz"))  # (H, W, D)
        mods.append(v)
    stacked = np.stack(mods, axis=0)                  # (4, H, W, D)
    depth = stacked.shape[3]
    # Crop each axial slice (4, H, W) individually -> (4, S, S)
    cropped = np.stack(
        [_center_crop_2d(stacked[:, :, :, z], size) for z in range(depth)],
        axis=-1,
    )                                                  # (4, S, S, D)
    return cropped


def _tta_transforms():
    """8 transforms = identity, h-flip, v-flip, hv-flip, and the same 4 rotated 90 deg.
    Returns list of (forward, inverse) pairs for batched 2D tensors (B, C, H, W) or
    label maps (B, H, W). Each fn must take and return a tensor of the same shape."""
    def ident(x): return x
    def hflip(x): return torch.flip(x, dims=[-1])
    def vflip(x): return torch.flip(x, dims=[-2])
    def hvflip(x): return torch.flip(x, dims=[-1, -2])

    def rot(k):
        def f(x): return torch.rot90(x, k=k, dims=[-2, -1])
        return f

    forwards = [ident, hflip, vflip, hvflip, rot(1), rot(2), rot(3),
                lambda x: hflip(rot(1)(x))]
    inverses = [ident, hflip, vflip, hvflip, rot(3), rot(2), rot(1),
                lambda x: rot(3)(hflip(x))]
    return list(zip(forwards, inverses))


@torch.no_grad()
def predict_volume(model, patient_dir: Path, device: torch.device,
                   size: int = CFG.img_size, batch: int = 16,
                   tta: bool = False) -> np.ndarray:
    """Run the 2D model across all axial slices and stack the predictions.
    Returns (S, S, D) with integer class labels.

    If tta=True, averages softmax probabilities over 8 flip/rotation transforms.
    """
    vol = _build_input_volume(patient_dir, size)      # (4, S, S, D)
    _, _, _, depth = vol.shape

    # Transpose to (D, 4, S, S) for batched forward passes
    slices = torch.from_numpy(vol.transpose(3, 0, 1, 2)).float()

    transforms = _tta_transforms() if tta else [(lambda x: x, lambda x: x)]

    preds = []
    for i in range(0, depth, batch):
        chunk = slices[i:i + batch].to(device, non_blocking=True)
        prob_sum = None
        for fwd, inv in transforms:
            logits = model(fwd(chunk))
            probs = torch.softmax(logits, dim=1)
            probs = inv(probs)
            prob_sum = probs if prob_sum is None else prob_sum + probs
        preds.append(prob_sum.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0).transpose(1, 2, 0)   # (S, S, D)


def _evaluate(pred: np.ndarray, patient_dir: Path, size: int) -> dict | None:
    """Compute WT/TC/ET Dice between pred (S, S, D) and ground truth."""
    seg_path = patient_dir / f"{patient_dir.name}_seg.nii.gz"
    if not seg_path.exists():
        return None
    gt = _remap_labels(_load_nii(seg_path))           # (H, W, D)
    depth = gt.shape[2]
    # Crop each axial slice (H, W) -> (S, S), matching what predict_volume did
    gt_cropped = np.stack(
        [_center_crop_2d(gt[:, :, z], size) for z in range(depth)],
        axis=-1,
    )                                                  # (S, S, D)
    p = torch.from_numpy(pred)
    t = torch.from_numpy(gt_cropped)
    return {r: dice_score(p, t, r) for r in ("WT", "TC", "ET")}


def _save_montage(patient_dir: Path, pred: np.ndarray, out: Path,
                  size: int = CFG.img_size, n: int = 6):
    """Plot n evenly-spaced slices around the predicted-tumor center."""
    tumor_per_slice = (pred > 0).sum(axis=(0, 1))
    if tumor_per_slice.sum() == 0:
        center = pred.shape[2] // 2
    else:
        center = int(np.argmax(tumor_per_slice))
    half = max(n // 2, 1)
    z_list = np.linspace(max(center - 20, 0),
                         min(center + 20, pred.shape[2] - 1),
                         num=n, dtype=int)

    flair = _zscore(_load_nii(patient_dir / f"{patient_dir.name}_flair.nii.gz"))
    flair = np.stack(
        [_center_crop_2d(flair[:, :, z], size) for z in range(flair.shape[2])],
        axis=-1,
    )

    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    for ax, z in zip(axes, z_list):
        ax.imshow(flair[:, :, z], cmap="gray")
        ax.imshow(colorize_mask(pred[:, :, z]))
        ax.set_title(f"z={z}"); ax.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", required=True,
                        help="patient directory name, e.g. BraTS2021_00000")
    parser.add_argument("--ckpt", type=Path,
                        default=CFG.ckpt_dir / "unet_best.pt")
    parser.add_argument("--save-nifti", action="store_true",
                        help="also save prediction as .nii.gz")
    parser.add_argument("--tta", action="store_true",
                        help="enable 8x test-time augmentation (slower, higher Dice)")
    args = parser.parse_args()

    patient_dir = CFG.data_root / args.patient
    if not patient_dir.exists():
        raise FileNotFoundError(patient_dir)
    if not args.ckpt.exists():
        raise FileNotFoundError(args.ckpt)

    device = torch.device(CFG.device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model = UNet(CFG.in_channels, CFG.num_classes, CFG.base_channels).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[info] loaded {args.ckpt}  (best Dice={ckpt.get('best_dice', '?')})")

    print(f"[info] predicting {patient_dir.name} (tta={args.tta}) ...")
    pred = predict_volume(model, patient_dir, device, tta=args.tta)
    out_dir = CFG.output_dir / "predictions" / patient_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "pred.npy", pred)
    print(f"  -> {out_dir / 'pred.npy'}  shape={pred.shape}")

    if args.save_nifti:
        # Map back to BraTS labels (3 -> 4) before saving for fairness
        out = pred.copy().astype(np.uint8)
        out[out == 3] = 4
        nib.save(nib.Nifti1Image(out, affine=np.eye(4)),
                 str(out_dir / "pred.nii.gz"))
        print(f"  -> {out_dir / 'pred.nii.gz'}")

    scores = _evaluate(pred, patient_dir, CFG.img_size)
    if scores is not None:
        print("[dice]  " + "  ".join(f"{r}={v:.3f}" for r, v in scores.items()))

    montage = out_dir / "montage.png"
    _save_montage(patient_dir, pred, montage)
    print(f"  -> {montage}")


if __name__ == "__main__":
    main()
