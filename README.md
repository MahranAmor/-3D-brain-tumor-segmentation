# 🧠 GlioScan

> 3D brain tumor segmentation on BraTS 2021 with a U-Net pipeline, FastAPI web UI, and **mean Dice 0.942**.

GlioScan trains 2D and 3D U-Net models on the BraTS 2021 multi-modal MRI dataset
(FLAIR, T1, T1ce, T2) and serves predictions through a clean web interface — drop
the 4 NIfTI volumes for a patient, click **Predict**, and see the tumor overlaid
on axial slices in seconds.

---

## ✨ Highlights

| Metric | Score |
|---|---|
| **Mean Dice (3D U-Net)** | **0.9420** |
| Whole Tumor (WT) | 0.926 |
| Tumor Core (TC) | 0.953 |
| Enhancing Tumor (ET) | 0.946 |
| Trained on | 600 patients (subset of BraTS 2021's 1251) |
| Hardware | Single NVIDIA RTX 4050 Laptop (6 GB VRAM) |
| 3D training wall time | ~80 minutes |

---

## 🏗️ Project structure

```
gliosсan/
├── src/                              # Core PyTorch pipeline
│   ├── config.py                     # paths, hyperparameters, seeds
│   ├── dataset.py                    # 2D slice dataset + DataLoader
│   ├── dataset3d.py                  # 3D volume dataset + DataLoader
│   ├── model.py                      # 2D U-Net
│   ├── model3d.py                    # 3D U-Net
│   ├── losses.py                     # Dice + CE combo
│   ├── metrics.py                    # WT / TC / ET Dice
│   ├── train.py                      # 2D training entry point
│   ├── train3d.py                    # 3D training entry point
│   ├── infer.py                      # 2D inference (supports TTA)
│   ├── visualize.py                  # plotting helpers
│   └── smoke_test.py                 # end-to-end sanity check
│
├── scripts/                          # one-shot data tools
│   ├── extract_brats_tar.py          # extract first N patients from Kaggle tar
│   ├── preprocess.py                 # 2D slice cache (.npy)
│   └── preprocess3d.py               # 3D volume cache (.npy)
│
├── app/                              # FastAPI web service
│   ├── main.py                       # /predict endpoint
│   └── templates/index.html          # upload UI
│
├── notebooks/
│   └── 01_eda.ipynb                  # dataset exploration
│
├── outputs/
│   ├── checkpoints/                  # trained models (.pt)
│   └── predictions/                  # per-patient inference outputs
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick start

### 1. Install

```bash
git clone https://github.com/<your-username>/gliosсan.git
cd gliosсan
pip install -r requirements.txt
```

For GPU support, install the CUDA build of PyTorch instead:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Get the data

Download BraTS 2021 from Kaggle:
https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1

Place `BraTS2021_Training_Data.tar` anywhere and extract the first 600 patients:

```bash
python scripts/extract_brats_tar.py --tar /path/to/BraTS2021_Training_Data.tar --limit 600
```

### 3. Preprocess

```bash
python scripts/preprocess.py    # 2D slices (.npy cache, ~22 GB)
python scripts/preprocess3d.py  # 3D volumes (.npy cache, ~15 GB)
```

### 4. Train

```bash
python -m src.train     # 2D U-Net, ~3-4 hours on RTX 4050
python -m src.train3d   # 3D U-Net, ~80 min on RTX 4050  (recommended)
```

Best checkpoints are saved to `outputs/checkpoints/`.

### 5. Predict (CLI)

```bash
python -m src.infer --patient BraTS2021_00009                    # 2D
python -m src.infer --patient BraTS2021_00009 --tta              # 2D + 8x TTA
python -m src.infer --patient BraTS2021_00009 --save-nifti       # also write .nii.gz
```

Outputs land in `outputs/predictions/<patient>/`:
- `pred.npy` — the prediction volume
- `montage.png` — 6-slice visualization
- `pred.nii.gz` — optional NIfTI for radiologist review

### 6. Web UI

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**, drop the 4 modality `.nii.gz` files, click **Predict**.

---

## 🔬 What's inside

### Pipeline overview

```
NIfTI (4 modalities) → z-score normalize → center-crop H/W → resize depth
                                                                     ↓
                                            3D U-Net (16 base channels, 5.9M params)
                                                                     ↓
                                  (B, 4, 96, 128, 128) → (B, 4, 96, 128, 128) → argmax
                                                                     ↓
                                                       4-class segmentation map
```

### Label convention

BraTS uses `{0, 1, 2, 4}`. Internally we remap label `4 → 3` for contiguous indices:

| Index | Region |
|---|---|
| 0 | background |
| 1 | NCR / NET (necrotic / non-enhancing core) |
| 2 | ED (peritumoral edema) |
| 3 | ET (enhancing tumor) — original label 4 |

Evaluation regions follow the BraTS protocol:

- **WT** (Whole Tumor) = classes {1, 2, 3}
- **TC** (Tumor Core)  = classes {1, 3}
- **ET** (Enhancing)   = class {3}

### Design choices

| Choice | Why |
|---|---|
| **2D U-Net (baseline) + 3D U-Net (best)** | 2D is fast & low-VRAM; 3D uses inter-slice context → +0.047 Dice |
| **Pre-extracted `.npy` slices/volumes** | Replaces 300 MB/sample NIfTI loads with ~100 KB reads — frees the GPU from I/O starvation |
| **Patient-level train/val split** | Avoids leakage between sets |
| **Dice + Cross-Entropy loss** | Dice optimizes overlap; CE stabilizes early-training gradients |
| **Cosine LR + AMP mixed precision** | Faster convergence, less VRAM |
| **Center-crop instead of resize for H, W** | Preserves tumor pixel scale (resize would distort the model's calibration) |
| **Depth resize for 3D** | Brings 155 axial slices down to 96 to fit 6 GB VRAM |

---

## 📊 Results

### Final 3D U-Net (per-region Dice)

| Region | Dice |
|---|---|
| Whole Tumor (WT) | **0.926** |
| Tumor Core (TC)  | **0.953** |
| Enhancing Tumor (ET) | **0.946** |
| **Mean** | **🥇 0.942** |

### Run-by-run comparison

| Run | Patients | Input | Epochs | Mean Dice |
|---|---|---|---|---|
| 2D U-Net (baseline) | 300 | 128² | 29 | 0.879 |
| 2D U-Net (tuned)    | 600 | 192² | 25 | 0.8955 |
| 2D U-Net + TTA      | 600 | 192² | — | 0.896 |
| **3D U-Net**        | **600** | **128²×96** | **56** | **0.9420** |

---

## 🛠️ Hardware requirements

| Mode | VRAM | Disk |
|---|---|---|
| 2D training (img_size=192, batch=16) | ~3.5 GB | ~22 GB cache |
| 3D training (96×128×128, batch=1) | ~4.5 GB | ~15 GB cache |
| Inference / FastAPI | ~1 GB | — |
| Full raw dataset (600 patients) | — | ~9 GB |

CPU-only is supported but ~50× slower; not recommended for training.

---

## ⚠️ Limitations

- Trained on **600** of BraTS 2021's **1251** patients — using the full set would
  likely push Dice past 0.95.
- 3D model resizes depth from 155 → 96 to fit 6 GB VRAM. Full-resolution 3D
  inference would need a bigger GPU or patch-based prediction.
- This is research-grade code, **not for clinical use**.

---

## 📚 References

- BraTS 2021 challenge: https://www.synapse.org/brats2021
- Original U-Net paper: Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- Dataset (Kaggle mirror): https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1

---

## 📄 License

MIT — see `LICENSE`.
