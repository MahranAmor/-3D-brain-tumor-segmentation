"""Loss functions for multi-class segmentation."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Multi-class soft Dice loss (averaged over foreground classes)."""

    def __init__(self, num_classes: int, smooth: float = 1.0, ignore_bg: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_bg = ignore_bg

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B, C, H, W); target: (B, H, W) long
        probs = F.softmax(logits, dim=1)
        target_1h = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()

        start = 1 if self.ignore_bg else 0
        probs = probs[:, start:]
        target_1h = target_1h[:, start:]

        dims = (0, 2, 3)
        inter = (probs * target_1h).sum(dims)
        denom = probs.sum(dims) + target_1h.sum(dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class DiceCELoss(nn.Module):
    """Weighted sum of Dice and Cross-Entropy."""

    def __init__(self, num_classes: int, dice_weight: float = 1.0,
                 ce_weight: float = 1.0, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.dice = DiceLoss(num_classes)
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice_w = dice_weight
        self.ce_w = ce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dice_w * self.dice(logits, target) + self.ce_w * self.ce(logits, target)
