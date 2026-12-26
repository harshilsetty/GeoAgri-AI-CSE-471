"""Download and verify curated external open datasets for GeoAgri-AI.

Disk-safe ingestion (< 80 MB total) preserving all production models and registries.
Stores datasets under `datasets/external/` (gitignored).
"""

import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "datasets" / "external"


def download_file(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    req = urllib.request.Request(url, headers={"User-Agent": "GeoAgri-AI/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            f.write(chunk)
    return dest.stat().st_size


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"datasets": {}}

    # ------------------------------------------------------------------
    # 1. India Crop Yield Prediction (Hugging Face, Apache 2.0, ~918 KB)
    # ------------------------------------------------------------------
    crop_dir = OUT_DIR / "india_crop_yield"
    crop_files = [
        "data/train-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    ]
    crop_bytes = 0
    for rel in crop_files:
        url = f"https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction/resolve/main/{rel}"
        crop_bytes += download_file(url, crop_dir / Path(rel).name)
    summary["datasets"]["india_crop_yield"] = {
        "repo": "dhyann2815/india-crop-yield-prediction",
        "url": "https://huggingface.co/datasets/dhyann2815/india-crop-yield-prediction",
        "license": "Apache-2.0",
        "local_dir": str(crop_dir.relative_to(ROOT)),
        "size_mb": round(crop_bytes / (1024 * 1024), 3),
        "kaggle_companion": "https://www.kaggle.com/datasets/zoya77/indian-historical-crop-yield-and-weather-data",
    }
    print(f"[1/3] India Crop Yield downloaded: {crop_bytes / 1024:.1f} KB")

    # ------------------------------------------------------------------
    # 2. Tamil Nadu Satellite Archaeology (Hugging Face, CC-BY-4.0, ~6 MB subset)
    # ------------------------------------------------------------------
    tn_dir = OUT_DIR / "tamilnadu_satellite_archaeology"
    tn_files = [
        "data/sites.csv",
        "data/sites.geojson",
        "data/train.parquet",
        "data/gedi_lidar_tracks.csv",
        "data/isro_bhuvan_layers.csv",
        "imagery/candidate_1_audit.jpg",
        "imagery/candidate_5_audit.jpg",
        "imagery/porpanaikottai_audit.jpg",
        "imagery/vallam_audit.jpg",
        "imagery/gingee_fortress_recon.png",
        "imagery/vallam_recon.png",
    ]
    tn_bytes = 0
    for rel in tn_files:
        url = f"https://huggingface.co/datasets/sanjeevafk/tamilnadu-satellite-archaeology/resolve/main/{rel}"
        tn_bytes += download_file(url, tn_dir / rel)
    summary["datasets"]["tamilnadu_satellite_archaeology"] = {
        "repo": "sanjeevafk/tamilnadu-satellite-archaeology",
        "url": "https://huggingface.co/datasets/sanjeevafk/tamilnadu-satellite-archaeology",
        "license": "CC-BY-4.0",
        "local_dir": str(tn_dir.relative_to(ROOT)),
        "size_mb": round(tn_bytes / (1024 * 1024), 3),
        "full_scale_companion": "https://huggingface.co/datasets/lldbrett/archaeological-sites-caa2025",
    }
    print(f"[2/3] Tamil Nadu Satellite Archaeology downloaded: {tn_bytes / (1024 * 1024):.2f} MB")

    # ------------------------------------------------------------------
    # 3. Landslide4Sense Curated Subset (Hugging Face, MIT, ~46 MB: 20 train + 5 val)
    # ------------------------------------------------------------------
    ls_dir = OUT_DIR / "landslide4sense_subset"
    ls_bytes = 0
    # Train indices 1..20, Val indices 1..5
    for idx in range(1, 21):
        img_url = f"https://huggingface.co/datasets/ibm-nasa-geospatial/Landslide4sense/resolve/main/images/train/image_{idx}.h5"
        msk_url = f"https://huggingface.co/datasets/ibm-nasa-geospatial/Landslide4sense/resolve/main/annotations/train/mask_{idx}.h5"
        ls_bytes += download_file(img_url, ls_dir / "images" / "train" / f"image_{idx}.h5")
        ls_bytes += download_file(msk_url, ls_dir / "annotations" / "train" / f"mask_{idx}.h5")
    for idx in range(1, 6):
        img_url = f"https://huggingface.co/datasets/ibm-nasa-geospatial/Landslide4sense/resolve/main/images/validation/image_{idx}.h5"
        msk_url = f"https://huggingface.co/datasets/ibm-nasa-geospatial/Landslide4sense/resolve/main/annotations/validation/mask_{idx}.h5"
        ls_bytes += download_file(img_url, ls_dir / "images" / "validation" / f"image_{idx}.h5")
        ls_bytes += download_file(msk_url, ls_dir / "annotations" / "validation" / f"mask_{idx}.h5")

    summary["datasets"]["landslide4sense_subset"] = {
        "repo": "ibm-nasa-geospatial/Landslide4sense",
        "url": "https://huggingface.co/datasets/ibm-nasa-geospatial/Landslide4sense",
        "license": "MIT",
        "local_dir": str(ls_dir.relative_to(ROOT)),
        "train_pairs": 20,
        "val_pairs": 5,
        "size_mb": round(ls_bytes / (1024 * 1024), 3),
        "note": "Disk-safe curated subset (25 patches, 14-band Sentinel-2 + ALOS PALSAR Slope/DEM + pixel masks). Full dataset is 8.99 GB (4,844 patches).",
    }
    print(f"[3/3] Landslide4Sense curated subset downloaded: {ls_bytes / (1024 * 1024):.2f} MB")

    manifest_path = OUT_DIR / "MANIFEST.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"SUCCESS: Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
