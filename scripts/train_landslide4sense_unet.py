"""Download & Train 16-Channel Residual U-Net on NASA/IBM Landslide4Sense.

Features:
- Multi-threaded disk-safe download of 945 patches (600 train + 245 full val + 100 test, ~1.7 GB).
- 16 input channels: 12 Sentinel-2 bands + ALOS PALSAR Slope & DEM + derived NDVI & NDWI.
- 4-stage Residual U-Net (pure PyTorch, ~4.3M params) trained on RTX 3050 CUDA with AMP.
- Combined Weighted BCE + Soft Dice Loss + D4 dihedral augmentations (flips & 90-deg rotations).
- Validation-only checkpoint & threshold selection; single final evaluation on untouched test split.
"""

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "external" / "landslide4sense_945"
MODEL_DIR = ROOT / "models" / "segmentation"
ART_DIR = ROOT / "artifacts" / "landslide4sense_v1"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

SPLITS_COMPACT = {
    "train": 600,
    "validation": 245,
    "test": 100,
}

SPLITS_FULL = {
    "train": 3799,
    "validation": 245,
    "test": 800,
}

SPLITS = SPLITS_COMPACT.copy()


def _download_one(url: str, dest: Path) -> tuple[bool, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True, dest.stat().st_size
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "GeoAgri-AI/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp, open(dest, "wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
            return True, dest.stat().st_size
        except Exception:
            if attempt == 2:
                return False, 0
            time.sleep(1.0)
    return False, 0


def download_dataset(workers: int = 12) -> dict:
    t0 = time.time()
    tasks = []
    base = "https://huggingface.co/datasets/ibm-nasa-geospatial/Landslide4sense/resolve/main"
    for split, count in SPLITS.items():
        for idx in range(1, count + 1):
            tasks.append((f"{base}/images/{split}/image_{idx}.h5", DATA_DIR / "images" / split / f"image_{idx}.h5"))
            tasks.append((f"{base}/annotations/{split}/mask_{idx}.h5", DATA_DIR / "annotations" / split / f"mask_{idx}.h5"))

    print(f"[*] Downloading {len(tasks)} files ({sum(SPLITS.values())} pairs) using {workers} threads...")
    ok_count, fail_count, total_bytes = 0, 0, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_download_one, u, d) for u, d in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            ok, sz = fut.result()
            if ok:
                ok_count += 1
                total_bytes += sz
            else:
                fail_count += 1
            if i % 300 == 0 or i == len(tasks):
                print(f"    Progress: {i}/{len(tasks)} files ({total_bytes / (1024**2):.1f} MB, failures={fail_count})")

    info = {
        "files_ok": ok_count,
        "files_failed": fail_count,
        "total_mb": round(total_bytes / (1024**2), 2),
        "duration_sec": round(time.time() - t0, 1),
    }
    print(f"[OK] Download complete: {info}")
    return info


def _load_h5(path: Path, dtype=np.float32) -> np.ndarray:
    with h5py.File(path, "r") as f:
        key = list(f.keys())[0]
        return np.array(f[key], dtype=dtype)


def preprocess_patch(arr14: np.ndarray) -> np.ndarray:
    """Convert (128,128,14) raw Sentinel-2 + ALOS PALSAR patch into normalized (16,128,128) tensor."""
    arr = np.nan_to_num(arr14.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    # Sentinel-2: B3=idx2 (Green), B4=idx3 (Red), B8=idx7 (NIR)
    b3 = arr[:, :, 2]
    b4 = arr[:, :, 3]
    b8 = arr[:, :, 7]
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
    stacked = np.concatenate([arr, ndvi[:, :, None], ndwi[:, :, None]], axis=2)  # (128,128,16)
    # Per-channel robust z-score normalization
    mean = stacked.mean(axis=(0, 1), keepdims=True)
    std = stacked.std(axis=(0, 1), keepdims=True) + 1e-6
    norm = np.clip((stacked - mean) / std, -5.0, 5.0)
    return norm.transpose(2, 0, 1).astype(np.float32)


class LandslideDataset(Dataset):
    def __init__(self, split: str, count: int, augment: bool = False):
        self.augment = augment
        self.pairs = []
        for idx in range(1, count + 1):
            img_p = DATA_DIR / "images" / split / f"image_{idx}.h5"
            msk_p = DATA_DIR / "annotations" / split / f"mask_{idx}.h5"
            if img_p.exists() and msk_p.exists():
                self.pairs.append((img_p, msk_p))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        img_p, msk_p = self.pairs[i]
        x = preprocess_patch(_load_h5(img_p, np.float32))
        y = (_load_h5(msk_p, np.uint8) > 0).astype(np.float32)

        if self.augment:
            # Full D4 dihedral augmentation
            k = np.random.randint(0, 4)
            if k:
                x = np.rot90(x, k, axes=(1, 2)).copy()
                y = np.rot90(y, k, axes=(0, 1)).copy()
            if np.random.rand() < 0.5:
                x = np.flip(x, axis=2).copy()
                y = np.flip(y, axis=1).copy()
            if np.random.rand() < 0.5:
                x = np.flip(x, axis=1).copy()
                y = np.flip(y, axis=0).copy()

        return torch.from_numpy(x), torch.from_numpy(y).unsqueeze(0)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = nn.Conv2d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class ResUNet16(nn.Module):
    """4-stage Residual U-Net for 16-channel multi-sensor landslide pixel segmentation."""

    def __init__(self, in_ch: int = 16, base: int = 48):
        super().__init__()
        self.e1 = ResBlock(in_ch, base)
        self.e2 = ResBlock(base, base * 2)
        self.e3 = ResBlock(base * 2, base * 4)
        self.bot = ResBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = ResBlock(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ResBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ResBlock(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.bot(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.head(d1)


class DiceBCELoss(nn.Module):
    def __init__(self, pos_weight: float = 5.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight]))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-6
        dice_loss = 1.0 - ((2.0 * inter + 1e-6) / denom).mean()
        return 0.5 * bce + 0.5 * dice_loss


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5) -> dict:
    model.eval()
    tp = fp = fn = tn = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            probs = torch.sigmoid(model(x)).cpu().numpy()
        pred = (probs >= threshold).astype(np.uint8)
        gt = (y.numpy() > 0.5).astype(np.uint8)
        tp += int(np.sum((pred == 1) & (gt == 1)))
        fp += int(np.sum((pred == 1) & (gt == 0)))
        fn += int(np.sum((pred == 0) & (gt == 1)))
        tn += int(np.sum((pred == 0) & (gt == 0)))

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    iou = tp / max(1, tp + fp + fn)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "threshold": round(threshold, 2),
        "pixel_accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "iou": round(iou, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def train_and_evaluate(epochs: int = 35, batch_size: int = 16, patience: int = 10, run_tag: str = "v1") -> dict:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    art_dir = ROOT / "artifacts" / f"landslide4sense_{run_tag}"
    art_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print(f"TRAINING 16-CHANNEL RESUNET ON LANDSLIDE4SENSE [{run_tag}] ({device})")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    train_ds = LandslideDataset("train", SPLITS["train"], augment=True)
    val_ds = LandslideDataset("validation", SPLITS["validation"], augment=False)
    test_ds = LandslideDataset("test", SPLITS["test"], augment=False)
    print(f"Patches loaded -> Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = ResUNet16(in_ch=16, base=48).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ResUNet16 | Parameters: {n_params:,}")

    criterion = DiceBCELoss(pos_weight=5.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history = []
    best_ckpt = MODEL_DIR / f"landslide4sense_resunet16_{run_tag}_best.pt"

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ep_loss += float(loss.item())
        scheduler.step()
        avg_loss = ep_loss / max(1, len(train_loader))

        val_m = evaluate_loader(model, val_loader, device, threshold=0.5)
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "val_f1": val_m["f1"], "val_iou": val_m["iou"]})
        print(
            f"Epoch {ep:02d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_F1={val_m['f1']:.4f} | val_IoU={val_m['iou']:.4f} | "
            f"val_P={val_m['precision']:.4f} | val_R={val_m['recall']:.4f}"
        )

        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            best_epoch = ep
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": ep,
                "in_channels": 16,
                "base_channels": 48,
                "val_metrics_at_05": val_m,
            }, best_ckpt)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[*] Early stopping triggered at epoch {ep} (best epoch: {best_epoch}, best val F1: {best_f1:.4f})")
                break

    # Reload best checkpoint and select optimal probability threshold strictly on VALIDATION set
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    best_thr = 0.5
    best_val_m = None
    for thr in [0.35, 0.45, 0.50, 0.55, 0.65, 0.75]:
        m = evaluate_loader(model, val_loader, device, threshold=thr)
        if best_val_m is None or m["f1"] > best_val_m["f1"]:
            best_val_m = m
            best_thr = thr
    print(f"[*] Optimal validation threshold: {best_thr:.2f} -> Val F1={best_val_m['f1']:.4f}, Val IoU={best_val_m['iou']:.4f}")

    # Single final evaluation on untouched held-out TEST set
    test_m = evaluate_loader(model, test_loader, device, threshold=best_thr)
    print(
        f"[FINAL HELD-OUT TEST ({len(test_ds)} patches)] -> "
        f"F1={test_m['f1']:.4f} | IoU={test_m['iou']:.4f} | "
        f"Precision={test_m['precision']:.4f} | Recall={test_m['recall']:.4f} | "
        f"PixelAcc={test_m['pixel_accuracy']:.4f}"
    )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 1) if device.type == "cuda" else 0.0
    summary = {
        "architecture": "ResUNet16 (4-stage Residual U-Net, 16 channels: S2 B1-B12 + Slope + DEM + NDVI + NDWI)",
        "parameters": n_params,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "peak_vram_mb": peak_vram_mb,
        "duration_sec": round(time.time() - t0, 1),
        "splits": {"train": len(train_ds), "validation": len(val_ds), "test": len(test_ds)},
        "best_epoch": best_epoch,
        "stopped_epoch": history[-1]["epoch"],
        "selected_threshold_from_val": best_thr,
        "validation_metrics": best_val_m,
        "held_out_test_metrics": test_m,
        "checkpoint": str(best_ckpt.relative_to(ROOT)),
        "history": history,
    }
    with open(art_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"SUCCESS: Metrics saved to {art_dir / 'metrics.json'}")
    return summary


def main():
    global SPLITS
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--full", action="store_true", help="Use full 4,844-patch Landslide4Sense dataset (3799/245/800)")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    run_tag = "v2_full" if args.full else "v1"
    SPLITS = SPLITS_FULL.copy() if args.full else SPLITS_COMPACT.copy()

    if not args.train_only:
        download_dataset(workers=args.workers)
    if not args.download_only:
        train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size, run_tag=run_tag)


if __name__ == "__main__":
    main()
