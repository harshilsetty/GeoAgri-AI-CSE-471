"""Inference service for the trained 16-channel Landslide4Sense ResUNet16 pixel segmentation model.

Accepts 14-band Sentinel-2 + ALOS PALSAR (.h5) patches, computes NDVI & NDWI (16 channels),
runs pixel-level segmentation on CUDA/CPU, and returns base64 PNG overlays + statistics.
"""

import base64
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CKPT = ROOT / "models" / "segmentation" / "landslide4sense_resunet16_v2_full_best.pt"
FALLBACK_CKPT = ROOT / "models" / "segmentation" / "landslide4sense_resunet16_best.pt"

_LOCK = threading.Lock()
_CACHED_MODEL: Optional[nn.Module] = None
_CACHED_DEVICE: Optional[torch.device] = None
_CACHED_THRESHOLD: float = 0.60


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


def _resolve_checkpoint() -> Optional[Path]:
    for cand in (DEFAULT_CKPT, FALLBACK_CKPT):
        if cand.exists():
            return cand
    return None


def _get_model() -> tuple[nn.Module, torch.device]:
    global _CACHED_MODEL, _CACHED_DEVICE
    with _LOCK:
        if _CACHED_MODEL is not None and _CACHED_DEVICE is not None:
            return _CACHED_MODEL, _CACHED_DEVICE
        ckpt_path = _resolve_checkpoint()
        if ckpt_path is None:
            raise FileNotFoundError("No trained ResUNet16 checkpoint found in models/segmentation/")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = ResUNet16(in_ch=int(ckpt.get("in_channels", 16)), base=int(ckpt.get("base_channels", 48))).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _CACHED_MODEL = model
        _CACHED_DEVICE = device
        return model, device


def _to_data_url(rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_rgb_preview(arr14: np.ndarray) -> np.ndarray:
    """Create a stretched RGB visualization from Sentinel-2 B4 (Red=3), B3 (Green=2), B2 (Blue=1)."""
    rgb = np.stack([arr14[:, :, 3], arr14[:, :, 2], arr14[:, :, 1]], axis=2).astype(np.float32)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
    lo = np.percentile(rgb, 2)
    hi = np.percentile(rgb, 98)
    scaled = np.clip((rgb - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def _preprocess_14_to_16(arr14: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr14.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    b3, b4, b8 = arr[:, :, 2], arr[:, :, 3], arr[:, :, 7]
    ndvi = (b8 - b4) / (b8 + b4 + 1e-6)
    ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
    stacked = np.concatenate([arr, ndvi[:, :, None], ndwi[:, :, None]], axis=2)
    mean = stacked.mean(axis=(0, 1), keepdims=True)
    std = stacked.std(axis=(0, 1), keepdims=True) + 1e-6
    norm = np.clip((stacked - mean) / std, -5.0, 5.0)
    return norm.transpose(2, 0, 1).astype(np.float32)


@torch.no_grad()
def predict_landslide_h5(h5_path: str | Path, threshold: float = _CACHED_THRESHOLD) -> dict[str, Any]:
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"HDF5 patch not found: {path}")

    with h5py.File(path, "r") as f:
        key = list(f.keys())[0]
        arr14 = np.array(f[key], dtype=np.float32)

    if arr14.ndim != 3 or arr14.shape[2] != 14:
        raise ValueError(f"Expected 14-channel (H, W, 14) Sentinel-2 + ALOS PALSAR patch, got shape {arr14.shape}")

    model, device = _get_model()
    tensor = torch.from_numpy(_preprocess_14_to_16(arr14)).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        prob_map = torch.sigmoid(model(tensor)).squeeze().cpu().numpy()

    mask = (prob_map >= float(threshold)).astype(np.uint8)
    landslide_pct = round(float(mask.mean() * 100.0), 2)
    max_prob = round(float(prob_map.max()), 4)
    mean_slope = round(float(np.nan_to_num(arr14[:, :, 12]).mean()), 2)
    mean_dem = round(float(np.nan_to_num(arr14[:, :, 13]).mean()), 2)

    rgb = _extract_rgb_preview(arr14)
    # Upscale 128x128 -> 384x384 for crisp UI presentation
    rgb_big = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_CUBIC)
    mask_big = cv2.resize(mask, (384, 384), interpolation=cv2.INTER_NEAREST)
    prob_u8 = cv2.resize((np.clip(prob_map, 0.0, 1.0) * 255).astype(np.uint8), (384, 384), interpolation=cv2.INTER_CUBIC)

    overlay = rgb_big.copy()
    overlay[mask_big == 1] = (overlay[mask_big == 1] * 0.35 + np.array([239, 68, 68]) * 0.65).astype(np.uint8)

    heat_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    prob_overlay = cv2.addWeighted(rgb_big, 0.55, heat_rgb, 0.45, 0)

    return {
        "model": "ResUNet16 (Landslide4Sense v2_full)",
        "device": str(device),
        "threshold": float(threshold),
        "patch_shape": list(arr14.shape),
        "landslide_pixel_percent": landslide_pct,
        "max_landslide_probability": max_prob,
        "risk_level": "HIGH" if landslide_pct >= 5.0 else "MODERATE" if landslide_pct >= 1.0 else "LOW",
        "terrain_stats": {
            "mean_slope_band": mean_slope,
            "mean_dem_band": mean_dem,
        },
        "images": {
            "sentinel2_rgb": _to_data_url(rgb_big),
            "pixel_mask_overlay": _to_data_url(overlay),
            "probability_heatmap": _to_data_url(prob_overlay),
        },
    }
