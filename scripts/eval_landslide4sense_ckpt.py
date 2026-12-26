"""Evaluate a saved ResUNet16 checkpoint on full validation (245) and held-out test (739) splits."""

import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_landslide4sense_unet as tl  # noqa: E402


def main():
    tl.SPLITS = tl.SPLITS_FULL.copy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ROOT / "models" / "segmentation" / "landslide4sense_resunet16_v2_full_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f"Loaded checkpoint epoch={ckpt.get('epoch')} | val@0.5={ckpt.get('val_metrics_at_05')}")

    model = tl.ResUNet16(in_ch=16, base=48).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    val_ds = tl.LandslideDataset("validation", tl.SPLITS["validation"], augment=False)
    test_ds = tl.LandslideDataset("test", tl.SPLITS["test"], augment=False)
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=24, shuffle=False, num_workers=0, pin_memory=True)

    best_thr, best_val = 0.5, None
    for thr in [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        m = tl.evaluate_loader(model, val_loader, device, threshold=thr)
        print(f"  Val thr={thr:.2f} -> F1={m['f1']:.4f} | IoU={m['iou']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f}")
        if best_val is None or m["f1"] > best_val["f1"]:
            best_val, best_thr = m, thr

    test_m = tl.evaluate_loader(model, test_loader, device, threshold=best_thr)
    print(
        f"[FINAL UNTOUCHED TEST ({len(test_ds)} patches, thr={best_thr:.2f})] -> "
        f"F1={test_m['f1']:.4f} | IoU={test_m['iou']:.4f} | "
        f"P={test_m['precision']:.4f} | R={test_m['recall']:.4f} | "
        f"PixelAcc={test_m['pixel_accuracy']:.4f}"
    )

    art_dir = ROOT / "artifacts" / "landslide4sense_v2_full"
    art_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "architecture": "ResUNet16 (4-stage Residual U-Net, 16 channels: S2 B1-B12 + Slope + DEM + NDVI + NDWI)",
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "splits": {"train": 3729, "validation": len(val_ds), "test": len(test_ds)},
        "best_epoch": ckpt.get("epoch"),
        "selected_threshold_from_val": best_thr,
        "validation_metrics": best_val,
        "held_out_test_metrics": test_m,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
    }
    out_json = art_dir / "metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"SUCCESS: Saved {out_json}")


if __name__ == "__main__":
    main()
