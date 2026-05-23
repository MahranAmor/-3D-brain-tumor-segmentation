"""FastAPI service for BraTS tumor segmentation.

Usage:
    cd "d:/deep project"
    python -m uvicorn app.main:app --reload --port 8000
    # open http://127.0.0.1:8000 in browser

Upload 4 NIfTI files (FLAIR, T1, T1ce, T2) -> see slice montage with tumor overlay.
"""
from __future__ import annotations

import base64
import io
import shutil
import sys
import tempfile
import time
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from src.config import CFG
from src.dataset import _center_crop_2d, _load_nii, _zscore
from src.dataset3d import PATCH_D, PATCH_HW
from src.model3d import UNet3D
from src.visualize import colorize_mask


APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

# ----------------------------- model loading --------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH = CFG.ckpt_dir / "unet3d_best.pt"

_model: UNet3D | None = None


def get_model() -> UNet3D:
    global _model
    if _model is None:
        if not CKPT_PATH.exists():
            raise RuntimeError(f"Checkpoint not found: {CKPT_PATH}")
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
        model = UNet3D(CFG.in_channels, CFG.num_classes, base=16).to(DEVICE)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        _model = model
        print(f"[app] loaded {CKPT_PATH.name}  best Dice={ckpt['best_dice']:.4f}  device={DEVICE}")
    return _model


# ----------------------------- inference -------------------------------------

def _resize_depth(vol: np.ndarray, target_d: int, mode: str) -> np.ndarray:
    """vol: (..., D, H, W). Interpolate along D to target_d."""
    t = torch.from_numpy(vol).float()
    if t.ndim == 3:                          # (D, H, W)
        t = t.unsqueeze(0).unsqueeze(0)      # (1, 1, D, H, W)
    elif t.ndim == 4:                        # (C, D, H, W)
        t = t.unsqueeze(0)                   # (1, C, D, H, W)
    else:
        raise ValueError(vol.shape)
    align = None if mode == "nearest" else False
    out = F.interpolate(t, size=(target_d, t.size(3), t.size(4)),
                        mode=mode, align_corners=align)
    out = out.squeeze(0)
    if vol.ndim == 3:
        out = out.squeeze(0)
    return out.numpy()


@torch.no_grad()
def predict_uploaded(flair_path: Path, t1_path: Path, t1ce_path: Path,
                     t2_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Run the 3D U-Net on 4 uploaded NIfTI volumes.

    Returns:
        pred:  (D', H, W) int prediction at patch resolution (96, 128, 128)
        flair: (D', H, W) float32 normalized FLAIR for overlay
    """
    model = get_model()

    paths = {"flair": flair_path, "t1": t1_path, "t1ce": t1ce_path, "t2": t2_path}
    mods = [_zscore(_load_nii(paths[m])) for m in ("flair", "t1", "t1ce", "t2")]
    # (H, W, D) -> stack channels -> transpose to (C, D, H, W)
    image_vol = np.stack(mods, axis=0).transpose(0, 3, 1, 2)        # (4, D, H, W)

    # Center-crop H, W to PATCH_HW
    depth = image_vol.shape[1]
    image_vol = np.stack(
        [_center_crop_2d(image_vol[:, z], PATCH_HW) for z in range(depth)],
        axis=1,
    )                                                                # (4, D, S, S)

    # Resize depth to PATCH_D
    image_vol = _resize_depth(image_vol, PATCH_D, mode="trilinear")  # (4, D', S, S)

    x = torch.from_numpy(image_vol.astype(np.float32)).unsqueeze(0).to(DEVICE)
    logits = model(x)                                                # (1, C, D', S, S)
    pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()             # (D', S, S)
    flair = image_vol[0]                                             # (D', S, S)
    return pred, flair


# ----------------------------- visualization --------------------------------

def make_montage(pred: np.ndarray, flair: np.ndarray, n: int = 8) -> bytes:
    """pred and flair are both (D, H, W). Returns PNG bytes."""
    depth = pred.shape[0]
    tumor_per_slice = (pred > 0).sum(axis=(1, 2))
    if tumor_per_slice.sum() == 0:
        # no tumor predicted - just sample evenly
        z_list = np.linspace(0, depth - 1, n, dtype=int)
        msg = "No tumor predicted."
    else:
        center = int(np.argmax(tumor_per_slice))
        half = depth // 4
        z_list = np.linspace(max(center - half, 0),
                             min(center + half, depth - 1), n, dtype=int)
        n_tumor_voxels = int((pred > 0).sum())
        msg = f"Predicted tumor voxels: {n_tumor_voxels:,}"

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)
    for ax, z in zip(axes, z_list):
        ax.imshow(flair[z], cmap="gray")
        ax.imshow(colorize_mask(pred[z]))
        ax.set_title(f"z={z}", fontsize=10)
        ax.axis("off")
    for ax in axes[len(z_list):]:
        ax.axis("off")
    fig.suptitle(msg, fontsize=12)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ----------------------------- routes ---------------------------------------

app = FastAPI(title="BraTS Tumor Segmenter")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request, name="index.html",
        context={"result_img": None},
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    flair: UploadFile = File(...),
    t1: UploadFile = File(...),
    t1ce: UploadFile = File(...),
    t2: UploadFile = File(...),
):
    if not all(f.filename.endswith((".nii", ".nii.gz")) for f in (flair, t1, t1ce, t2)):
        raise HTTPException(status_code=400,
                            detail="All four files must be .nii or .nii.gz")

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        paths = {}
        for name, upload in zip(("flair", "t1", "t1ce", "t2"),
                                 (flair, t1, t1ce, t2)):
            out = tmp_dir / f"{name}.nii.gz"
            with out.open("wb") as f:
                shutil.copyfileobj(upload.file, f)
            paths[name] = out

        pred, flair_vol = predict_uploaded(
            paths["flair"], paths["t1"], paths["t1ce"], paths["t2"],
        )
        png_bytes = make_montage(pred, flair_vol)

    dt = time.time() - t0
    b64 = base64.b64encode(png_bytes).decode()
    return templates.TemplateResponse(
        request=request, name="index.html",
        context={"result_img": b64, "elapsed": f"{dt:.1f}s"},
    )
