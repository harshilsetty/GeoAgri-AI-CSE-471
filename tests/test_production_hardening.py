"""Production hardening regression tests: spatial cache, CORS, latency headers, upload guards."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api.backend_api import MAX_UPLOAD_BYTES, app  # noqa: E402
from src.geospatial.spatial_cache import cache_get, cache_set, make_spatial_key  # noqa: E402

client = TestClient(app)


def test_spatial_cache_roundtrip():
    key = make_spatial_key("unit_test_ns", 15.33512, 76.46012, precision=3)
    cache_set(key, {"elevation": 438.5}, ttl_seconds=120)
    assert cache_get(key) == {"elevation": 438.5}


def test_debug_system_and_process_time_header():
    resp = client.get("/debug/system", headers={"Origin": "http://localhost:3000"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert "X-Process-Time-Ms" in resp.headers
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_reject_invalid_image_signature():
    resp = client.post(
        "/api/predict",
        data={"lat": "15.335", "lon": "76.46"},
        files={"image": ("fake.jpg", b"not-a-real-image-payload", "image/jpeg")},
    )
    assert resp.status_code == 400
    assert "signature" in resp.json()["detail"]["error"].lower()


def test_reject_oversized_upload():
    oversized = b"\xff\xd8\xff" + (b"\x00" * (MAX_UPLOAD_BYTES + 16))
    resp = client.post(
        "/api/predict",
        data={"lat": "15.335", "lon": "76.46"},
        files={"image": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert resp.status_code == 413


def test_metrics_endpoints():
    r_json = client.get("/metrics")
    assert r_json.status_code == 200
    data = r_json.json()
    assert data["total_requests"] >= 1
    assert "p50" in data["latency_ms"] and "p95" in data["latency_ms"]

    r_prom = client.get("/metrics/prometheus")
    assert r_prom.status_code == 200
    assert "geoagri_requests_total" in r_prom.text


def test_crop_v6_endpoint():
    resp = client.get("/api/agriculture/recommend?lat=15.335&lon=76.46&season=Kharif&topK=3&modelVersion=v6")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"]["version"] == "v6"
    assert len(body["recommendations"]) == 3


def test_landslide_resunet16_sample_endpoint():
    ckpt = ROOT / "models" / "segmentation" / "landslide4sense_resunet16_v2_full_best.pt"
    sample = ROOT / "datasets" / "external" / "landslide4sense_945" / "images" / "test" / "image_1.h5"
    if not (ckpt.exists() and sample.exists()):
        return  # Skip gracefully in CI where large .pt/.h5 are gitignored
    resp = client.get("/api/segmentation/landslide/sample?patch_id=1&threshold=0.60")
    assert resp.status_code == 200
    body = resp.json()
    assert "ResUNet16" in body["model"]
    assert body["images"]["pixel_mask_overlay"].startswith("data:image/png;base64,")
    assert body["images"]["probability_heatmap"].startswith("data:image/png;base64,")
    assert 0.0 <= body["landslide_pixel_percent"] <= 100.0
