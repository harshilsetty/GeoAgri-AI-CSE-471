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
