"""Training entry point.

Run from project root:
    python -m src.train
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .config import CFG, set_seed
from .dataset import build_dataloaders
from .losses import DiceCELoss
from .metrics import DiceMeter
from .model import UNet


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, use_amp):
    model.train()
    running = 0.0
    pbar = tqdm(loader, desc="train", leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running += loss.item() * x.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return running / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device, use_amp):
    model.eval()
    meter = DiceMeter()
    running = 0.0
    for x, y in tqdm(loader, desc="val  ", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast(enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        meter.update(logits.float(), y)
        running += loss.item() * x.size(0)
    return running / len(loader.dataset), meter.compute()


def main():
    cfg = CFG
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    print(f"[info] device = {device}")

    print("[info] building dataloaders ...")
    train_loader, val_loader = build_dataloaders(cfg)
    print(f"[info] train slices = {len(train_loader.dataset)} | "
          f"val slices = {len(val_loader.dataset)}")

    model = UNet(cfg.in_channels, cfg.num_classes, cfg.base_channels).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = DiceCELoss(cfg.num_classes)
    scaler = GradScaler(enabled=cfg.amp)

    best_dice = 0.0
    epochs_no_improve = 0
    ckpt_path = cfg.ckpt_dir / "unet_best.pt"

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer,
                                     criterion, scaler, device, cfg.amp)
        val_loss, dices = validate(model, val_loader, criterion, device, cfg.amp)
        scheduler.step()
        mean_dice = sum(dices.values()) / len(dices)

        dt = time.time() - t0
        print(f"epoch {epoch:03d} | {dt:5.1f}s | "
              f"train {train_loss:.4f} | val {val_loss:.4f} | "
              f"WT {dices['WT']:.3f}  TC {dices['TC']:.3f}  ET {dices['ET']:.3f} "
              f"| mean {mean_dice:.3f}")

        if mean_dice > best_dice:
            best_dice = mean_dice
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "opt_state": optimizer.state_dict(),
                "best_dice": best_dice,
                "config": cfg.__dict__,
            }, ckpt_path)
            print(f"  -> saved {ckpt_path.name} (mean Dice {best_dice:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.early_stop_patience:
                print(f"[info] early stopping after {epoch} epochs")
                break

    print(f"[done] best mean Dice = {best_dice:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
