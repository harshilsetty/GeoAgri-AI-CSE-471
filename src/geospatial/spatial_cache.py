"""Lightweight thread-safe SQLite + in-memory spatial TTL cache for geospatial API calls.

Reduces redundant calls to Open-Elevation, Open-Meteo, and ISRIC SoilGrids by caching
results keyed by (namespace, rounded lat/lon grid cell).
"""

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

_LOCK = threading.Lock()
_MEM_CACHE: dict[str, tuple[float, Any]] = {}

_DEFAULT_DB_PATH = Path(
    os.getenv(
        "GEOAGRI_SPATIAL_CACHE_DB",
        str(Path(__file__).resolve().parents[2] / "artifacts" / "cache" / "spatial_cache.sqlite"),
    )
)


def _get_conn() -> sqlite3.Connection:
    _DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_DEFAULT_DB_PATH), timeout=5.0)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS spatial_cache (
            cache_key TEXT PRIMARY KEY,
            expires_at REAL NOT NULL,
            payload TEXT NOT NULL
        )
        """
    )
    return conn


def make_spatial_key(namespace: str, lat: float, lon: float, precision: int = 3, extra: str = "") -> str:
    return f"{namespace}:{round(float(lat), precision)}:{round(float(lon), precision)}:{extra}"


def cache_get(key: str) -> Optional[Any]:
    now = time.time()
    with _LOCK:
        hit = _MEM_CACHE.get(key)
        if hit is not None:
            exp, val = hit
            if exp > now:
                return val
            _MEM_CACHE.pop(key, None)

        try:
            with _get_conn() as conn:
                row = conn.execute(
                    "SELECT expires_at, payload FROM spatial_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row and row[0] > now:
                    val = json.loads(row[1])
                    _MEM_CACHE[key] = (row[0], val)
                    return val
        except Exception:
            return None
    return None


def cache_set(key: str, value: Any, ttl_seconds: int = 21600) -> None:
    exp = time.time() + max(60, int(ttl_seconds))
    with _LOCK:
        _MEM_CACHE[key] = (exp, value)
        try:
            with _get_conn() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO spatial_cache (cache_key, expires_at, payload) VALUES (?, ?, ?)",
                    (key, exp, json.dumps(value)),
                )
        except Exception:
            pass
