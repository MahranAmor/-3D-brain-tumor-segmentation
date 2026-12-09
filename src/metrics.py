"""BraTS evaluation metrics.

After label remap, classes are:
    0 = background
    1 = NCR / NET (necrotic / non-enhancing core)
    2 = ED (peritumoral edema)
    3 = ET (enhancing tumor — was label 4)

Standard BraTS regions:
    WT (Whole Tumor)    = {1, 2, 3}
    TC (Tumor Core)     = {1, 3}
    ET (Enhancing Tumor) = {3}
"""
from __future__ import annotations

import torch


def _region_masks(pred: torch.Tensor, target: torch.Tensor, region: str):
    if region == "WT":
        p = (pred > 0)
        t = (target > 0)
    elif region == "TC":
        p = (pred == 1) | (pred == 3)
        t = (target == 1) | (target == 3)
    elif region == "ET":
        p = (pred == 3)
        t = (target == 3)
    else:
        raise ValueError(region)
    return p, t


@torch.no_grad()
def dice_score(pred: torch.Tensor, target: torch.Tensor,
               region: str, smooth: float = 1e-6) -> float:
    """Dice over a BraTS region given hard predictions (B, H, W) long."""
    p, t = _region_masks(pred, target, region)
    inter = (p & t).sum().float()
    denom = p.sum().float() + t.sum().float()
    if denom == 0:
        return 1.0   # both empty -> perfect by convention
    return ((2.0 * inter + smooth) / (denom + smooth)).item()


class DiceMeter:
    """Accumulates region Dice scores across a validation epoch."""

    REGIONS = ("WT", "TC", "ET")

    def __init__(self):
        self.reset()

    def reset(self):
        self.sums = {r: 0.0 for r in self.REGIONS}
        self.counts = {r: 0 for r in self.REGIONS}

    def update(self, logits: torch.Tensor, target: torch.Tensor):
        pred = logits.argmax(dim=1)              # (B, H, W)
        for b in range(pred.size(0)):
            for r in self.REGIONS:
                self.sums[r] += dice_score(pred[b], target[b], r)
                self.counts[r] += 1

    def compute(self) -> dict:
        return {r: self.sums[r] / max(self.counts[r], 1) for r in self.REGIONS}

    def mean(self) -> float:
        d = self.compute()
        return sum(d.values()) / len(d)
