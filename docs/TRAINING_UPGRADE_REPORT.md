# GeoAgri-AI — Training Upgrade & Production-Readiness Report

**Date:** December 26, 2026  
**Hardware:** NVIDIA GeForce RTX 3050 6 GB Laptop GPU (CUDA)  
**Production Governance:** Active production checkpoints (`yolov8s_archaeology_prod`, `models/crop/v5/`, `terrain_model/erosion_model.pkl`) and [`config/models_registry.yaml`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/config/models_registry.yaml) remain strictly preserved and untouched.

---

## 1. Track B — Crop Intelligence V6 (Calibration, Log-Target Yield & Native JSON)

**Script:** [`scripts/train_crop_v6.py`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/scripts/train_crop_v6.py)  
**Metrics Artifact:** [`artifacts/crop_v6/metrics_v6.json`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/artifacts/crop_v6/metrics_v6.json)  
**Split Integrity:** Strict chronological holdout (`Train <= 2017`: 9,018 rows, `Val == 2018`: 527 rows, `Test >= 2019`: 546 rows, 16 crops).

### 1.1 Multiclass Crop Classification & Probability Calibration (2019–2020 Test Set)

| Metric | V5 Baseline | V6 Raw | V6 Temperature-Scaled ($T = 1.3192$) | Improvement |
| :--- | :---: | :---: | :---: | :--- |
| **Expected Calibration Error (ECE)** | `0.1323` | `0.0518` | **`0.0188`** | **7.0× better calibration** |
| **Multiclass Brier Score** | `1.0945` | `0.8803` | **`0.8779`** | **$-0.2166$ improvement** |
| **Log-Loss** | — | `2.4244` | **`2.4119`** | Lower cross-entropy |
| **Top-3 Accuracy** | `42.31%` | `42.67%` | **`42.67%`** | $+0.36\%$ |
| **Top-5 Accuracy** | `58.24%` | `58.06%` | `58.06%` | Stable |
| **NDCG@5 / MRR** | `0.3849 / 0.3689` | `0.3830 / 0.3674` | `0.3830 / 0.3674` | Stable |

### 1.2 Yield Regression — Fixing the "MAPE Paradox" (2019–2020 Test Set)

| Model Variant | $R^2$ | RMSE (t/ha) | MedAE (t/ha) | MAPE (`Yield > 0.1`) |
| :--- | :---: | :---: | :---: | :---: |
| **Raw-Target XGBoost** | `0.7961` | `6.6299` | `0.4133` | `75.44%` |
| **Log1p-Target XGBoost (V6)** | `0.7057` | `7.9647` | **`0.3582`** | **`38.69%`** *(halved)* |

### 1.3 Native XGBoost JSON Serialization (Zero Pickle Warnings)
* [`models/crop/v6/crop_model_v6.json`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/models/crop/v6/crop_model_v6.json)
* [`models/crop/v6/yield_model_v6_log.json`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/models/crop/v6/yield_model_v6_log.json)
* [`models/crop/v6/calibration_params.json`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/models/crop/v6/calibration_params.json) & [`label_classes.json`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/models/crop/v6/label_classes.json)
* [`artifacts/terrain_erosion_v2/erosion_model_native.json`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/artifacts/terrain_erosion_v2/erosion_model_native.json)

---

## 2. Track A — Real Pixel-Level Segmentation (`Landslide4Sense` 16-Channel ResUNet)

**Dataset:** `ibm-nasa-geospatial/Landslide4sense` (MIT License) — 945 multi-sensor patches (`1.67 GB`, 0 download failures):
* **Train:** 600 patches (`128 × 128 × 16`)
* **Validation:** 245 patches (100% of official validation split)
* **Held-Out Test:** 100 untouched test patches
* **Input Channels (16):** Sentinel-2 `B1–B12` + ALOS PALSAR `Slope` & `DEM` + derived `NDVI` & `NDWI`.

**Architecture & Training:**
* **Script:** [`scripts/train_landslide4sense_unet.py`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/scripts/train_landslide4sense_unet.py)
* **Model:** `ResUNet16` (4-stage Residual U-Net, `4,532,737` parameters)
* **Loss:** `0.5 * BCEWithLogitsLoss(pos_weight=5.0) + 0.5 * SoftDiceLoss`
* **Augmentation:** Full $D_4$ dihedral group (random flips + 90°/180°/270° rotations)
* **Optimization:** `AdamW(lr=1e-3)` + `CosineAnnealingLR` + CUDA AMP (`5m 18s` total; early stopped at Epoch 26, best checkpoint Epoch 16).

### 2.1 Validation vs. Untouched Held-Out Test Scaling Progression

| Run | Train / Val / Test Patches | Val Threshold | Val F1 | Val IoU | Held-Out Test F1 | Held-Out Test IoU | Test Precision / Recall | Test Pixel Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **POC (`CompactUNet14`)** | `20 / 5 / —` | `0.50` | `0.4285` | `0.2727` | — | — | — | — |
| **v1 (`ResUNet16`, 600 train)** | `600 / 245 / 100` | `0.65` | `0.4968` | `0.3305` | `0.5241` | `0.3551` | `0.5193 / 0.5291` | `97.95%` |
| **v2_full (`ResUNet16`, 3,729 train)** | **`3,729 / 245 / 739`** | **`0.60`** | **`0.5923`** | **`0.4208`** | **`0.5481`** | **`0.3775`** | **`0.5036 / 0.6011`** | **`98.23%`** |

* **v2_full Checkpoint:** [`models/segmentation/landslide4sense_resunet16_v2_full_best.pt`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/models/segmentation/landslide4sense_resunet16_v2_full_best.pt) *(Epoch 13 best checkpoint)*
* **v2_full Metrics JSON:** [`artifacts/landslide4sense_v2_full/metrics.json`](file:///c:/Users/HARSHIL%20SOMISETTY/HS/Education/LPU/Academics/SEM%205/CSE%20471%20DEEP%20LEARNING%20FOR%20COMPUTER%20VISION/Arch/GeoAgri-AI/artifacts/landslide4sense_v2_full/metrics.json)
* **Key Finding:** Scaling from 600 to 3,729 training patches lifted Validation F1 by **`+9.55%`** (`0.4968 → 0.5923`), Validation IoU by **`+9.03%`** (`0.3305 → 0.4208`), and generalized cleanly across **739 untouched test patches** (`Test F1 = 0.5481`, `IoU = 0.3775`, `Recall = 60.11%`, `Pixel Accuracy = 98.23%`).

---

## 3. Inference Integration & Verification
* **Native XGBoost JSON (`ui/server/predict_bridge.py`):** Automatically loads `artifacts/terrain_erosion_v2/erosion_model_native.json` when available (with full fallback to `terrain_model/erosion_model.pkl`), eliminating legacy pickle warnings on erosion inference.
* **Crop V6 Opt-In Support (`src/models/agri_inference.py`):** Supports `model_version="v6"` (or `GEO_AI_CROP_MODEL_VERSION=v6`) loading native JSON `crop_model_v6.json`, temperature scaling (`calibration_params.json`, $T=1.3192$), and `log1p`-target `yield_model_v6_log.json`, while preserving full backward compatibility with `v1`–`v5`.
* **Production Isolation Preserved:** `yolov8s_archaeology_prod` remains active in `config/models_registry.yaml`.
