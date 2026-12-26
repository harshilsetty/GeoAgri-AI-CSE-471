import certifi
import numpy as np
import requests

try:
    from src.geospatial.spatial_cache import cache_get, cache_set, make_spatial_key
except ImportError:
    from spatial_cache import cache_get, cache_set, make_spatial_key


# TTLs: static terrain/soil (7 days), live 7-day weather (6 hours)
_TTL_STATIC_SEC = 7 * 24 * 3600
_TTL_WEATHER_SEC = 6 * 3600


def _fallback(value, default):
    return float(value) if value is not None else float(default)


def get_real_elevation(lat, lon):
    key = make_spatial_key("elevation", lat, lon, precision=3)
    cached = cache_get(key)
    if cached is not None:
        return float(cached)
    try:
        url = f"https://api.open-elevation.com/api/v1/lookup?locations={lat},{lon}"
        response = requests.get(url, timeout=5, verify=certifi.where())
        response.raise_for_status()
        val = float(response.json()["results"][0]["elevation"])
        cache_set(key, val, ttl_seconds=_TTL_STATIC_SEC)
        return val
    except Exception:
        return _fallback(None, 400.0)


def get_avg_rainfall(lat, lon):
    key = make_spatial_key("rainfall7d", lat, lon, precision=2)
    cached = cache_get(key)
    if cached is not None:
        return float(cached)
    try:
        url = (
            "https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}&daily=precipitation_sum&past_days=7"
        )
        response = requests.get(url, timeout=5, verify=certifi.where())
        response.raise_for_status()
        rainfall = response.json()["daily"]["precipitation_sum"]
        val = float(sum(rainfall) / len(rainfall)) if rainfall else 0.0
        cache_set(key, val, ttl_seconds=_TTL_WEATHER_SEC)
        return val
    except Exception:
        return _fallback(None, 25.0)


def get_soil_type(lat, lon):
    key = make_spatial_key("soil_clay", lat, lon, precision=2)
    cached = cache_get(key)
    if cached is not None:
        return int(cached)
    try:
        url = (
            "https://rest.isric.org/soilgrids/v2.0/properties/query?"
            f"lat={lat}&lon={lon}&property=clay&depth=0-5cm"
        )
        response = requests.get(url, timeout=5, verify=certifi.where())
        response.raise_for_status()
        clay = response.json()["properties"]["layers"][0]["depths"][0]["values"]["mean"]
        val = 3 if clay > 40 else 2 if clay > 20 else 1
        cache_set(key, val, ttl_seconds=_TTL_STATIC_SEC)
        return val
    except Exception:
        return 2


def get_slope(lat, lon):
    key = make_spatial_key("slope", lat, lon, precision=3)
    cached = cache_get(key)
    if cached is not None:
        return float(cached)
    try:
        # Batch 3 elevation lookups into a single HTTP request (3x faster than sequential calls)
        locs = f"{lat},{lon}|{lat + 0.001},{lon}|{lat},{lon + 0.001}"
        url = f"https://api.open-elevation.com/api/v1/lookup?locations={locs}"
        response = requests.get(url, timeout=5, verify=certifi.where())
        response.raise_for_status()
        results = response.json()["results"]
        base = float(results[0]["elevation"])
        north = float(results[1]["elevation"])
        east = float(results[2]["elevation"])
        cache_set(make_spatial_key("elevation", lat, lon, precision=3), base, ttl_seconds=_TTL_STATIC_SEC)
        if base == 400.0 and north == 400.0 and east == 400.0:
            return 15.0
        val = float((abs(north - base) + abs(east - base)) / 2)
        cache_set(key, val, ttl_seconds=_TTL_STATIC_SEC)
        return val
    except Exception:
        return _fallback(None, 15.0)


def extract_full_features(
    lat,
    lon,
    vegetation_ratio=0.0,
    boulders_ratio=0.0,
    ruins_ratio=0.0,
    structures_ratio=0.0,
):
    del boulders_ratio, ruins_ratio, structures_ratio
    slope = get_slope(lat, lon)
    return {
        "slope": slope,
        "rainfall": get_avg_rainfall(lat, lon),
        "soil": get_soil_type(lat, lon),
        "elevation": get_real_elevation(lat, lon),
        "vegetation": float(vegetation_ratio),
    }
