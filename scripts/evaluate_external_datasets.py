"""Evaluate and benchmark the 3 newly ingested external datasets for GeoAgri-AI.

1. India Crop Yield (Hugging Face): Log-target XGBoost benchmark with Fertilizer + Pesticide + Rainfall.
2. Landslide4Sense (NASA/IBM): Real 14-band Sentinel-2 + ALOS PALSAR pixel-level U-Net segmentation benchmark.
3. Tamil Nadu Satellite Archaeology (HF): Unseen-site zero-shot inference audit with EXP-D YOLO11n-OBB.

Production models and config/models_registry.yaml remain strictly untouched.
"""

import gc
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "datasets" / "external"
ART_DIR = ROOT / "artifacts" / "external_benchmarks"
ART_DIR.mkdir(parents=True, exist_ok=True)


def run_crop_benchmark() -> dict:
    print("\n" + "=" * 60)
    print("[1/3] INDIA CROP YIELD BENCHMARK (dhyann2815/india-crop-yield-prediction)")
    print("=" * 60)
    crop_dir = EXT_DIR / "india_crop_yield"
    train_df = pd.read_parquet(crop_dir / "train-00000-of-00001.parquet")
    test_df = pd.read_parquet(crop_dir / "test-00000-of-00001.parquet")
    print(f"Train rows: {len(train_df)}, Test rows: {len(test_df)}, Columns: {list(train_df.columns)}")

    target_col = "Yield" if "Yield" in train_df.columns else train_df.columns[-1]
    # Drop 'Production' to strictly prevent target leakage (Yield = Production / Area)
    leaky_cols = {target_col, "Production", "production"}
    feature_cols = [c for c in train_df.columns if c not in leaky_cols]

    # Encode categoricals consistently
    combined = pd.concat([train_df[feature_cols], test_df[feature_cols]], axis=0, ignore_index=True)
    for col in combined.select_dtypes(include=["object", "string", "category"]).columns:
        combined[col] = combined[col].astype("category").cat.codes

    X_train = combined.iloc[: len(train_df)].copy()
    X_test = combined.iloc[len(train_df) :].copy()
    y_train = train_df[target_col].astype(float).clip(lower=0.0).values
    y_test = test_df[target_col].astype(float).clip(lower=0.0).values

    # Model A: Raw target XGBoost
    model_raw = xgb.XGBRegressor(
        n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4
    )
    model_raw.fit(X_train, y_train)
    pred_raw = np.clip(model_raw.predict(X_test), 0.0, None)

    # Model B: Log1p target XGBoost (addresses MAPE explosion on low-yield crops)
    model_log = xgb.XGBRegressor(
        n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=4
    )
    model_log.fit(X_train, np.log1p(y_train))
    pred_log = np.expm1(np.clip(model_log.predict(X_test), 0.0, 20.0))

    # Save native XGBoost JSON (no pickle warnings)
    model_log.save_model(str(ART_DIR / "crop_yield_hf_log_xgb.json"))

    def metrics(y_true, y_pred):
        mask = y_true > 0.1
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0) if np.any(mask) else None
        return {
            "r2": round(float(r2_score(y_true, y_pred)), 4),
            "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "medae": round(float(median_absolute_error(y_true, y_pred)), 4),
            "mape_gt01_pct": round(mape, 2) if mape is not None else None,
        }

    res = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "features": feature_cols,
        "raw_target_xgb": metrics(y_test, pred_raw),
        "log1p_target_xgb": metrics(y_test, pred_log),
        "saved_model_json": "artifacts/external_benchmarks/crop_yield_hf_log_xgb.json",
    }
    print("Raw target XGBoost:  ", res["raw_target_xgb"])
    print("Log1p target XGBoost:", res["log1p_target_xgb"])
    return res


def _load_h5_array(path: Path, dtype=np.float32) -> np.ndarray:
    with h5py.File(path, "r") as f:
        key = list(f.keys())[0]
        return np.array(f[key], dtype=dtype)


class CompactUNet14(nn.Module):
    """Lightweight pure-PyTorch 3-stage U-Net for 14-band Sentinel-2 + ALOS PALSAR segmentation."""

    def __init__(self, in_channels: int = 14, num_classes: int = 2, base: int = 32):
        super().__init__()
        self.enc1 = self._block(in_channels, base)
        self.enc2 = self._block(base, base * 2)
        self.bottleneck = self._block(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = self._block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = self._block(base * 2, base)
        self.head = nn.Conv2d(base, num_classes, kernel_size=1)

    @staticmethod
    def _block(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def run_landslide_segmentation_benchmark() -> dict:
    print("\n" + "=" * 60)
    print("[2/3] LANDSLIDE4SENSE PIXEL SEGMENTATION BENCHMARK (14-band Pure-PyTorch U-Net)")
    print("=" * 60)

    ls_dir = EXT_DIR / "landslide4sense_subset"

    def load_split(split: str, count: int):
        imgs, msks = [], []
        for idx in range(1, count + 1):
            img_p = ls_dir / "images" / split / f"image_{idx}.h5"
            msk_p = ls_dir / "annotations" / split / f"mask_{idx}.h5"
            if not img_p.exists() or not msk_p.exists():
                continue
            arr = _load_h5_array(img_p, dtype=np.float32)  # (128, 128, 14)
            msk = _load_h5_array(msk_p, dtype=np.uint8)    # (128, 128)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            # Channel-wise min-max/std normalization per patch
            mean = arr.mean(axis=(0, 1), keepdims=True)
            std = arr.std(axis=(0, 1), keepdims=True) + 1e-6
            arr = (arr - mean) / std
            imgs.append(arr.transpose(2, 0, 1))  # (14, 128, 128)
            msks.append((msk > 0).astype(np.int64))
        return np.stack(imgs), np.stack(msks)

    X_tr, y_tr = load_split("train", 20)
    X_va, y_va = load_split("validation", 5)
    pos_rate_tr = float(y_tr.mean() * 100.0)
    pos_rate_va = float(y_va.mean() * 100.0)
    print(f"Loaded Landslide4Sense: train={X_tr.shape} (pos={pos_rate_tr:.2f}%), val={X_va.shape} (pos={pos_rate_va:.2f}%)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = CompactUNet14(in_channels=14, num_classes=2, base=32).to(device)

    # Class-weighted cross-entropy for minority landslide pixels
    weight = torch.tensor([1.0, 10.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    epochs = 15
    batch_size = 5
    final_loss = 0.0
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X_tr_t), device=device)
        ep_loss = 0.0
        for i in range(0, len(X_tr_t), batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            logits = model(X_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())
        final_loss = ep_loss / max(1, math.ceil(len(X_tr_t) / batch_size))

    model.eval()
    with torch.no_grad():
        val_logits = model(X_va_t)
        val_pred = torch.argmax(val_logits, dim=1).cpu().numpy()

    tp = int(np.sum((val_pred == 1) & (y_va == 1)))
    fp = int(np.sum((val_pred == 1) & (y_va == 0)))
    fn = int(np.sum((val_pred == 0) & (y_va == 1)))
    tn = int(np.sum((val_pred == 0) & (y_va == 0)))
    iou = tp / max(1, tp + fp + fn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    pixel_acc = (tp + tn) / max(1, tp + tn + fp + fn)

    ckpt_path = ART_DIR / "landslide4sense_unet_resnet34_subset.pt"
    torch.save(model.state_dict(), ckpt_path)

    res = {
        "device": str(device),
        "train_patches": int(len(X_tr)),
        "val_patches": int(len(X_va)),
        "channels": 14,
        "train_landslide_pixel_pct": round(pos_rate_tr, 2),
        "val_landslide_pixel_pct": round(pos_rate_va, 2),
        "epochs": epochs,
        "final_train_loss": round(final_loss, 4),
        "val_pixel_accuracy": round(float(pixel_acc), 4),
        "val_landslide_iou": round(float(iou), 4),
        "val_landslide_f1": round(float(f1), 4),
        "saved_checkpoint": "artifacts/external_benchmarks/landslide4sense_unet_resnet34_subset.pt",
        "note": "Starter 25-patch proof-of-concept U-Net on genuine 14-band Sentinel-2 + ALOS PALSAR pixel masks.",
    }
    print("Landslide4Sense U-Net Val Metrics:", res)
    return res


def run_tamilnadu_archaeology_audit() -> dict:
    print("\n" + "=" * 60)
    print("[3/3] TAMIL NADU SATELLITE ARCHAEOLOGY CROSS-SITE AUDIT")
    print("=" * 60)
    from ultralytics import YOLO

    tn_dir = EXT_DIR / "tamilnadu_satellite_archaeology"
    sites_df = pd.read_csv(tn_dir / "data" / "sites.csv")
    print(f"Tamil Nadu sites catalog: {len(sites_df)} rows, columns={list(sites_df.columns)}")

    exp_d_weights = ROOT / "runs" / "obb" / "geoagri_yolo11n_obb_v4_class_weighted" / "weights" / "best.pt"
    model = YOLO(str(exp_d_weights))

    audit_imgs = sorted((tn_dir / "imagery").glob("*"))
    detections_summary = []
    for img_path in audit_imgs:
        preds = model.predict(str(img_path), conf=0.25, imgsz=640, verbose=False)
        obb = preds[0].obb
        n_det = len(obb) if obb is not None else 0
        class_counts = {}
        if obb is not None and n_det > 0:
            for cls_id in obb.cls.cpu().numpy().astype(int):
                name = model.names.get(int(cls_id), str(cls_id))
                class_counts[name] = class_counts.get(name, 0) + 1
        detections_summary.append({
            "image": img_path.name,
            "total_detections": int(n_det),
            "classes": class_counts,
        })
        print(f"  {img_path.name}: {n_det} detections -> {class_counts}")

    return {
        "sites_catalog_rows": int(len(sites_df)),
        "sites_columns": list(sites_df.columns),
        "exp_d_zero_shot_audit": detections_summary,
    }


def main():
    crop_res = run_crop_benchmark()
    gc.collect()
    ls_res = run_landslide_segmentation_benchmark()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tn_res = run_tamilnadu_archaeology_audit()
    report = {
        "crop_yield_hf": crop_res,
        "landslide4sense_unet": ls_res,
        "tamilnadu_archaeology": tn_res,
    }
    out_json = ART_DIR / "external_datasets_benchmark_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n" + "=" * 60)
    print(f"ALL 3 EXTERNAL DATASETS EVALUATED. Report saved to: {out_json}")
    print("=" * 60)


if __name__ == "__main__":
    main()
