"""Crop Intelligence V6 — Calibrated Probabilities, Log-Target Yield & Native XGBoost JSON.

Improvements over V5 (strictly preserving chronological train<=2017 / val==2018 / test>=2019 split):
1. Temperature Scaling + Per-Class Isotonic Calibration fitted strictly on 2018 validation set
   to reduce Expected Calibration Error (ECE) and Brier Score on the 2019-2020 held-out test set.
2. Log1p-Target Yield Regressor to eliminate the "MAPE Paradox" on low-yield dryland pulses.
3. Native XGBoost JSON serialization (eliminating legacy pickle & sklearn version warnings).
4. Side-by-side native JSON export of terrain_model/erosion_model.pkl (production untouched).
"""

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    f1_score,
    log_loss,
    mean_absolute_error,
    median_absolute_error,
    ndcg_score,
    r2_score,
    root_mean_squared_error,
    top_k_accuracy_score,
)
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "src" / "preprocessing") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "preprocessing"))

import agri_features  # noqa: E402

DATASET_PATH = ROOT / "data" / "agriculture" / "v1.0" / "processed" / "crop_suitability_dataset.csv"
OUT_MODEL_DIR = ROOT / "models" / "crop" / "v6"
OUT_ART_DIR = ROOT / "artifacts" / "crop_v6"
OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUT_ART_DIR.mkdir(parents=True, exist_ok=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    one_hot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_mrr(probs: np.ndarray, y_true: np.ndarray) -> float:
    order = np.argsort(-probs, axis=1)
    rr = []
    for i, true_cls in enumerate(y_true):
        rank = int(np.where(order[i] == true_cls)[0][0]) + 1
        rr.append(1.0 / rank)
    return float(np.mean(rr))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = agri_features.engineer_dataframe(df.copy())
    feat_df = out[0] if isinstance(out, tuple) else out
    expected_26 = [
        "soil_ph", "nitrogen", "phosphorus", "potassium", "organic_carbon",
        "electrical_conductivity", "clay", "sand", "silt", "temperature_mean",
        "temperature_range", "humidity_mean", "rainfall_season", "rainfall_30d",
        "rainfall_90d", "soil_moisture", "et0", "elevation", "slope",
        "erosion_risk_score", "soil_fertility_index", "water_stress_index",
        "rainfall_deviation", "soil_moisture_index", "season_code", "texture_code",
    ]
    return feat_df[expected_26].astype(np.float32)


def main():
    t0 = time.time()
    print("=" * 70)
    print("GEOAGRI-AI CROP INTELLIGENCE V6 — CALIBRATION + LOG-YIELD + NATIVE JSON")
    print("=" * 70)

    df = pd.read_csv(DATASET_PATH)
    X_all = build_features(df)

    le = LabelEncoder()
    y_all = le.fit_transform(df["crop"].astype(str))
    classes = [str(c) for c in le.classes_]
    n_classes = len(classes)

    train_mask = df["year"] <= 2017
    val_mask = df["year"] == 2018
    test_mask = df["year"] >= 2019

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]
    print(f"Chronological Split -> Train: {len(X_train)}, Val(2018): {len(X_val)}, Test(>=2019): {len(X_test)}, Classes: {n_classes}")

    # 1. Train Crop Classifier V6 (regularized multiclass XGBoost on CUDA with CPU fallback)
    device = "cuda"
    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=180,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.2,
        reg_lambda=1.5,
        tree_method="hist",
        device=device,
        random_state=42,
    )
    try:
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    except Exception:
        device = "cpu"
        clf.set_params(device="cpu")
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    # Raw probabilities & logits
    val_logits = clf.predict(X_val, output_margin=True)
    test_logits = clf.predict(X_test, output_margin=True)
    test_probs_raw = softmax(test_logits)

    # 2. Temperature Scaling on 2018 Validation Set
    def nll_for_temp(temp: float) -> float:
        p = softmax(val_logits / temp)
        return float(log_loss(y_val, p, labels=list(range(n_classes))))

    opt = minimize_scalar(nll_for_temp, bounds=(0.5, 5.0), method="bounded")
    best_temp = float(opt.x)
    test_probs_temp = softmax(test_logits / best_temp)

    # 3. Per-Class Isotonic Calibration on 2018 Validation Set
    val_probs_temp = softmax(val_logits / best_temp)
    iso_models = []
    test_probs_iso = np.zeros_like(test_probs_temp)
    for c in range(n_classes):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(val_probs_temp[:, c], (y_val == c).astype(float))
        iso_models.append(iso)
        test_probs_iso[:, c] = iso.predict(test_probs_temp[:, c])
    row_sums = np.clip(test_probs_iso.sum(axis=1, keepdims=True), 1e-8, None)
    test_probs_iso = test_probs_iso / row_sums

    def eval_cls(probs: np.ndarray) -> dict:
        y_oh = np.eye(n_classes)[y_test]
        preds = np.argmax(probs, axis=1)
        return {
            "top1_acc": round(float(top_k_accuracy_score(y_test, probs, k=1, labels=range(n_classes))), 4),
            "top3_acc": round(float(top_k_accuracy_score(y_test, probs, k=3, labels=range(n_classes))), 4),
            "top5_acc": round(float(top_k_accuracy_score(y_test, probs, k=5, labels=range(n_classes))), 4),
            "ndcg_at_5": round(float(ndcg_score(y_oh, probs, k=5)), 4),
            "mrr": round(compute_mrr(probs, y_test), 4),
            "macro_f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
            "ece": round(compute_ece(probs, y_test), 4),
            "brier": round(compute_multiclass_brier(probs, y_test, n_classes), 4),
            "log_loss": round(float(log_loss(y_test, probs, labels=range(n_classes))), 4),
        }

    cls_raw = eval_cls(test_probs_raw)
    cls_temp = eval_cls(test_probs_temp)
    cls_iso = eval_cls(test_probs_iso)
    print(f"Optimal Temperature T = {best_temp:.4f}")
    print("Classifier Raw:        ", cls_raw)
    print("Classifier TempScaled: ", cls_temp)
    print("Classifier Temp+Iso:   ", cls_iso)

    # 4. Yield Regressor V6 (Log1p Target vs Raw Target)
    crop_dummies = pd.get_dummies(df["crop"], prefix="crop_is", dtype=np.float32)
    X_yield_all = pd.concat([X_all.reset_index(drop=True), crop_dummies.reset_index(drop=True)], axis=1)
    y_yield_all = df["yield"].astype(float).clip(lower=0.0).values

    Xy_tr, yy_tr = X_yield_all[train_mask.values], y_yield_all[train_mask.values]
    Xy_va, yy_va = X_yield_all[val_mask.values], y_yield_all[val_mask.values]
    Xy_te, yy_te = X_yield_all[test_mask.values], y_yield_all[test_mask.values]

    y_raw_reg = xgb.XGBRegressor(
        n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", device=device, random_state=42,
    )
    y_raw_reg.fit(Xy_tr, yy_tr, eval_set=[(Xy_va, yy_va)], verbose=False)
    pred_y_raw = np.clip(y_raw_reg.predict(Xy_te), 0.0, None)

    y_log_reg = xgb.XGBRegressor(
        n_estimators=250, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", device=device, random_state=42,
    )
    y_log_reg.fit(Xy_tr, np.log1p(yy_tr), eval_set=[(Xy_va, np.log1p(yy_va))], verbose=False)
    pred_y_log = np.expm1(np.clip(y_log_reg.predict(Xy_te), 0.0, 20.0))

    def eval_reg(y_true, y_pred) -> dict:
        mask = y_true > 0.1
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0) if np.any(mask) else 0.0
        return {
            "r2": round(float(r2_score(y_true, y_pred)), 4),
            "rmse_tha": round(float(root_mean_squared_error(y_true, y_pred)), 4),
            "mae_tha": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "medae_tha": round(float(median_absolute_error(y_true, y_pred)), 4),
            "mape_pct": round(mape, 2),
        }

    reg_raw = eval_reg(yy_te, pred_y_raw)
    reg_log = eval_reg(yy_te, pred_y_log)
    print("Yield Raw Target:  ", reg_raw)
    print("Yield Log1p Target:", reg_log)

    # 5. Save Native XGBoost JSON artifacts (zero pickle warnings)
    clf.save_model(str(OUT_MODEL_DIR / "crop_model_v6.json"))
    y_log_reg.save_model(str(OUT_MODEL_DIR / "yield_model_v6_log.json"))
    y_raw_reg.save_model(str(OUT_MODEL_DIR / "yield_model_v6_raw.json"))
    with open(OUT_MODEL_DIR / "label_classes.json", "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    with open(OUT_MODEL_DIR / "calibration_params.json", "w", encoding="utf-8") as f:
        json.dump({"temperature": best_temp, "method": "temperature_scaling_val2018"}, f, indent=2)

    # 6. Also export terrain_model/erosion_model.pkl to side-by-side native XGBoost JSON
    erosion_pkl = ROOT / "terrain_model" / "erosion_model.pkl"
    erosion_json = ROOT / "artifacts" / "terrain_erosion_v2" / "erosion_model_native.json"
    erosion_json.parent.mkdir(parents=True, exist_ok=True)
    if erosion_pkl.exists():
        er_model = joblib.load(erosion_pkl)
        er_model.get_booster().save_model(str(erosion_json))
        print(f"[OK] Exported native XGBoost JSON for erosion model -> {erosion_json}")

    summary = {
        "device": device,
        "duration_sec": round(time.time() - t0, 2),
        "split_counts": {"train": int(len(X_train)), "val_2018": int(len(X_val)), "test_2019_2020": int(len(X_test))},
        "temperature_T": round(best_temp, 4),
        "classifier_raw": cls_raw,
        "classifier_temp_scaled": cls_temp,
        "classifier_temp_isotonic": cls_iso,
        "yield_raw_target": reg_raw,
        "yield_log1p_target": reg_log,
        "artifacts": {
            "crop_model_json": "models/crop/v6/crop_model_v6.json",
            "yield_log_json": "models/crop/v6/yield_model_v6_log.json",
            "erosion_native_json": "artifacts/terrain_erosion_v2/erosion_model_native.json",
        },
    }
    with open(OUT_ART_DIR / "metrics_v6.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"SUCCESS: Crop V6 complete in {summary['duration_sec']}s -> {OUT_ART_DIR / 'metrics_v6.json'}")


if __name__ == "__main__":
    main()
