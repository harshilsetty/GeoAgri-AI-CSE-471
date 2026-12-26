from collections import deque
import json
import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

logger = logging.getLogger("geoagri.api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

MAX_UPLOAD_BYTES = int(os.getenv("GEOAGRI_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))  # 10 MB
_IMAGE_MAGIC_PREFIXES = (
    b"\xff\xd8\xff",       # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"RIFF",               # WEBP
    b"BM",                 # BMP
    b"II*\x00",            # TIFF (LE)
    b"MM\x00*",            # TIFF (BE)
)


_CUR = Path(__file__).resolve()
if _CUR.parent.name == "api" and _CUR.parents[1].name == "src":
    ROOT = _CUR.parents[2]
else:
    ROOT = _CUR.parent

BRIDGE_DIR = ROOT / "ui" / "server"
if not BRIDGE_DIR.exists():
    BRIDGE_DIR = ROOT / "geo-ai-ui" / "server"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from predict_bridge import (  # noqa: E402
    generate_insights,
    get_model_debug_info,
    predict,
    predict_point,
    recommend_crops,
)


app = FastAPI(title="GeoAgri-AI Agricultural Intelligence Backend", version="1.1.0")

_allowed_origins = [
    o.strip()
    for o in os.getenv("GEOAGRI_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_METRICS_LOCK = threading.Lock()
_METRICS_START_TIME = time.time()
_METRICS_TOTAL_REQUESTS = 0
_METRICS_ERROR_REQUESTS = 0
_METRICS_BY_ROUTE: dict[str, int] = {}
_METRICS_LATENCIES_MS: deque[float] = deque(maxlen=500)


@app.middleware("http")
async def add_process_time_and_log(request: Request, call_next):
    global _METRICS_TOTAL_REQUESTS, _METRICS_ERROR_REQUESTS
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    with _METRICS_LOCK:
        _METRICS_TOTAL_REQUESTS += 1
        if response.status_code >= 400:
            _METRICS_ERROR_REQUESTS += 1
        route_key = f"{request.method} {request.url.path}"
        _METRICS_BY_ROUTE[route_key] = _METRICS_BY_ROUTE.get(route_key, 0) + 1
        _METRICS_LATENCIES_MS.append(elapsed_ms)
    logger.info("method=%s path=%s status=%s elapsed_ms=%.2f", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


def _validate_image_bytes(image_bytes: bytes) -> None:
    if not image_bytes:
        raise HTTPException(status_code=400, detail={"error": "Uploaded image file is empty"})
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail={"error": f"Image exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)"},
        )
    if not any(image_bytes.startswith(sig) for sig in _IMAGE_MAGIC_PREFIXES):
        raise HTTPException(status_code=400, detail={"error": "Invalid or unsupported image file signature"})


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _normalize_key(value: Any) -> str:
    key = str(value or "").strip().strip('"').strip("'")
    if key.lower().startswith("bearer "):
        key = key.split(None, 1)[1].strip()
    return "".join(key.split())


def _validated_probability(raw_probability: Any, context: str) -> float:
    try:
        probability = float(raw_probability)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"error": f"Invalid probability type from {context}: {raw_probability}"}) from exc

    if not (0.0 <= probability <= 1.0):
        raise HTTPException(status_code=500, detail={"error": f"Out-of-range probability from {context}: {probability}"})

    return probability


@app.get("/health")
@app.get("/")
def health() -> dict[str, Any]:
    return {"ok": True}


@app.get("/debug/system")
def debug_system() -> dict[str, Any]:
    return {
        "ok": True,
        "version": "1.2.0",
        "artifacts": {
            "erosion_native_json": (ROOT / "artifacts" / "terrain_erosion_v2" / "erosion_model_native.json").exists(),
            "crop_v6_json": (ROOT / "models" / "crop" / "v6" / "crop_model_v6.json").exists(),
            "landslide_resunet16_v2_full": (ROOT / "models" / "segmentation" / "landslide4sense_resunet16_v2_full_best.pt").exists(),
        },
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
    }


@app.get("/metrics")
def get_metrics_json() -> dict[str, Any]:
    with _METRICS_LOCK:
        lats = sorted(_METRICS_LATENCIES_MS)
        total = _METRICS_TOTAL_REQUESTS
        errs = _METRICS_ERROR_REQUESTS
        by_route = dict(_METRICS_BY_ROUTE)
    p50 = lats[len(lats) // 2] if lats else 0.0
    p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else 0.0
    return {
        "uptime_sec": round(time.time() - _METRICS_START_TIME, 1),
        "total_requests": total,
        "error_requests": errs,
        "latency_ms": {"p50": round(p50, 2), "p95": round(p95, 2), "samples": len(lats)},
        "requests_by_route": by_route,
    }


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
def get_metrics_prometheus() -> str:
    m = get_metrics_json()
    lines = [
        "# HELP geoagri_requests_total Total HTTP requests handled",
        "# TYPE geoagri_requests_total counter",
        f"geoagri_requests_total {m['total_requests']}",
        "# HELP geoagri_errors_total Total HTTP 4xx/5xx responses",
        "# TYPE geoagri_errors_total counter",
        f"geoagri_errors_total {m['error_requests']}",
        "# HELP geoagri_latency_p50_ms Median HTTP latency in milliseconds",
        "# TYPE geoagri_latency_p50_ms gauge",
        f"geoagri_latency_p50_ms {m['latency_ms']['p50']}",
        "# HELP geoagri_latency_p95_ms 95th percentile HTTP latency in milliseconds",
        "# TYPE geoagri_latency_p95_ms gauge",
        f"geoagri_latency_p95_ms {m['latency_ms']['p95']}",
    ]
    return "\n".join(lines) + "\n"


@app.get("/api/segmentation/landslide/sample")
def api_landslide_sample(
    patch_id: int = Query(1, ge=1, le=800),
    threshold: float = Query(0.60, ge=0.05, le=0.95),
) -> dict[str, Any]:
    from src.vision.landslide_segmentation import predict_landslide_h5

    candidates = [
        ROOT / "datasets" / "external" / "landslide4sense_945" / "images" / "test" / f"image_{patch_id}.h5",
        ROOT / "datasets" / "external" / "landslide4sense_945" / "images" / "validation" / f"image_{patch_id}.h5",
        ROOT / "datasets" / "external" / "landslide4sense_subset" / "images" / "validation" / f"image_{patch_id}.h5",
    ]
    patch_path = next((p for p in candidates if p.exists()), None)
    if patch_path is None:
        raise HTTPException(status_code=404, detail={"error": f"Sample Landslide4Sense patch image_{patch_id}.h5 not found locally"})
    try:
        return predict_landslide_h5(patch_path, threshold=threshold)
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"error": f"Landslide segmentation failed: {exc}"}) from exc


@app.post("/api/segmentation/landslide")
async def api_landslide_upload(
    request: Request,
    threshold: float = Query(0.60, ge=0.05, le=0.95),
) -> dict[str, Any]:
    from src.vision.landslide_segmentation import predict_landslide_h5

    form = await request.form()
    patch_file = form.get("patch") or form.get("file")
    if patch_file is None:
        raise HTTPException(status_code=400, detail={"error": "HDF5 (.h5) 14-band patch file is required under field 'patch'"})
    raw = await patch_file.read()
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413 if len(raw) > MAX_UPLOAD_BYTES else 400, detail={"error": "Invalid or oversized HDF5 patch"})
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        return predict_landslide_h5(tmp_path, threshold=threshold)
    except Exception as exc:
        raise HTTPException(status_code=400, detail={"error": f"Failed to run ResUNet16 on uploaded patch: {exc}"}) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/debug/model")
def debug_model(
    lat: float = Query(22.5726),
    lon: float = Query(88.3639),
) -> dict[str, Any]:
    return get_model_debug_info(sample_lat=lat, sample_lon=lon)


@app.get("/api/agriculture/recommend")
def api_agriculture_recommend_get(
    lat: float = Query(15.335),
    lon: float = Query(76.46),
    season: str = Query("Kharif"),
    apiKey: str = Query(""),
    topK: int = Query(5),
    modelVersion: str | None = Query(None),
) -> dict[str, Any]:
    return recommend_crops(
        lat=lat,
        lon=lon,
        season=season,
        api_key=_normalize_key(apiKey),
        top_k=topK,
        model_version=modelVersion,
    )


@app.post("/api/agriculture/recommend")
async def api_agriculture_recommend_post(request: Request) -> dict[str, Any]:
    payload = await request.json()
    lat = float(payload.get("latitude", payload.get("lat", 15.335)))
    lon = float(payload.get("longitude", payload.get("lon", 76.46)))
    season = str(payload.get("season", "Kharif"))
    api_key = _normalize_key(payload.get("apiKey") or "")
    top_k = int(payload.get("topK", payload.get("top_k", 5)))
    model_version = payload.get("modelVersion", payload.get("model_version"))
    return recommend_crops(
        lat=lat,
        lon=lon,
        season=season,
        api_key=api_key,
        top_k=top_k,
        model_version=model_version,
    )


@app.post("/api/predict")
@app.post("/")
async def api_predict(request: Request, action: str = Query("predict")):
    action = str(action or "predict").strip().lower()

    if action == "crop":
        payload = await request.json()
        lat = float(payload.get("latitude", payload.get("lat", 15.335)))
        lon = float(payload.get("longitude", payload.get("lon", 76.46)))
        season = str(payload.get("season", "Kharif"))
        api_key = _normalize_key(payload.get("apiKey") or "")
        top_k = int(payload.get("topK", payload.get("top_k", 5)))
        return recommend_crops(
            lat=lat,
            lon=lon,
            season=season,
            api_key=api_key,
            top_k=top_k,
        )

    if action == "point":
        payload = await request.json()
        lat = float(payload.get("lat"))
        lon = float(payload.get("lon"))
        point_result = predict_point(
            lat=lat,
            lon=lon,
            api_key=_normalize_key(payload.get("apiKey") or ""),
            use_ai_insight=_to_bool(payload.get("useAiInsight", False)),
            include_shap=_to_bool(payload.get("includeShap", True)),
            vegetation_ratio=payload.get("vegetation"),
            boulders_ratio=payload.get("boulders"),
            ruins_ratio=payload.get("ruins"),
            structures_ratio=payload.get("structures"),
        )
        point_result["probability"] = _validated_probability(point_result.get("probability"), "point")
        return point_result

    if action == "insight":
        payload = await request.json()
        return generate_insights(
            metrics=payload.get("metrics") or {},
            probability=float(payload.get("probability", 0.0)),
            api_key=_normalize_key(payload.get("apiKey") or ""),
            include_ai_insight=_to_bool(payload.get("useAiInsight", True)),
            include_shap=_to_bool(payload.get("includeShap", True)),
        )

    if action not in {"predict", "batch"}:
        raise HTTPException(status_code=400, detail={"error": "Unsupported action"})

    form = await request.form()
    image = form.get("image")

    if action == "batch":
        if image is None:
            raise HTTPException(status_code=400, detail={"error": "Image file is required"})

        points_raw = str(form.get("points") or "[]")
        try:
            parsed_points = json.loads(points_raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail={"error": f"Invalid points payload: {exc}"})

        if not isinstance(parsed_points, list) or len(parsed_points) == 0:
            raise HTTPException(status_code=400, detail={"error": "At least one point is required"})

        image_bytes = await image.read()
        _validate_image_bytes(image_bytes)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(str(image.filename or "upload.jpg")).suffix or ".jpg") as tmp:
                tmp.write(image_bytes)
                tmp_path = tmp.name

            confidence = float(form.get("confidence") or 0.25)
            class_visibility = {
                "vegetation": _to_bool(form.get("showVegetation", True)),
                "ruins": _to_bool(form.get("showRuins", True)),
                "structures": _to_bool(form.get("showStructures", True)),
                "boulders": _to_bool(form.get("showBoulders", True)),
                "others": _to_bool(form.get("showOthers", True)),
            }
            use_ai_insight = _to_bool(form.get("useAiInsight", True))
            include_shap = _to_bool(form.get("includeShap", True))
            fast_mode = _to_bool(form.get("fastMode", True))
            api_key = _normalize_key(form.get("apiKey") or "")

            points = []
            for item in parsed_points[:30]:
                lat = float(item.get("lat"))
                lon = float(item.get("lon"))
                data = predict(
                    image_path=tmp_path,
                    lat=lat,
                    lon=lon,
                    api_key=api_key,
                    confidence=confidence,
                    class_visibility=class_visibility,
                    use_ai_insight=use_ai_insight,
                    include_shap=include_shap,
                    fast_mode=fast_mode,
                )
                points.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "probability": _validated_probability(data.get("probability"), "batch"),
                        "riskLabel": data.get("riskLabel", "MODERATE"),
                        "explanation": data.get("explanation"),
                        "shap": data.get("shap") or [],
                        "insightMode": data.get("insightMode"),
                        "insightStatus": data.get("insightStatus"),
                    }
                )

            return {"points": points, "truncated": len(parsed_points) > 30}
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    if image is None:
        raise HTTPException(status_code=400, detail={"error": "Image file is required"})

    image_bytes = await image.read()
    _validate_image_bytes(image_bytes)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(str(image.filename or "upload.jpg")).suffix or ".jpg") as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        lat = float(form.get("lat"))
        lon = float(form.get("lon"))
        confidence = float(form.get("confidence") or 0.25)
        class_visibility = {
            "vegetation": _to_bool(form.get("showVegetation", True)),
            "ruins": _to_bool(form.get("showRuins", True)),
            "structures": _to_bool(form.get("showStructures", True)),
            "boulders": _to_bool(form.get("showBoulders", True)),
            "others": _to_bool(form.get("showOthers", True)),
        }

        prediction = predict(
            image_path=tmp_path,
            lat=lat,
            lon=lon,
            api_key=_normalize_key(form.get("apiKey") or ""),
            confidence=confidence,
            class_visibility=class_visibility,
            use_ai_insight=_to_bool(form.get("useAiInsight", False)),
            include_shap=_to_bool(form.get("includeShap", False)),
            fast_mode=_to_bool(form.get("fastMode", True)),
        )
        prediction["probability"] = _validated_probability(prediction.get("probability"), "predict")
        return prediction
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)