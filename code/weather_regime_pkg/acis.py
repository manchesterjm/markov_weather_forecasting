"""ACIS daily-climate fetcher with per-station JSON file cache.

Cache schema (preserved from the original implementation):
    {"station": str, "start": "YYYY-MM-DD", "end": "YYYY-MM-DD",
     "data": [{"date": str, "maxt": float|None, "mint": float|None,
               "pcpn": float|None}, ...]}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import requests

ACIS_URL = "https://data.rcc-acis.org/StnData"
STATION = "KCOS"
START_DATE = "1948-04-01"
END_DATE = "2026-05-08"

CACHE_DIR = Path(__file__).resolve().parent.parent / "weather_data"


def _cache_path(station_id: str) -> Path:
    """Per-station cache file path. KCOS keeps its legacy filename."""
    if station_id.upper() == "KCOS":
        return CACHE_DIR / "kcos_daily_acis.json"
    return CACHE_DIR / f"{station_id.lower()}_daily_acis.json"


def _parse_temp(v) -> Optional[float]:
    if v in ("M", "S", None):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _parse_pcpn(v) -> Optional[float]:
    if v in ("M", None):
        return None
    if v == "T":
        return 0.0
    s = str(v).rstrip("A")
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def fetch_acis(station_id: str = STATION,
               start_date: str = START_DATE,
               end_date: str = END_DATE) -> list[dict]:
    """Fetch daily climate from ACIS, with per-station file cache.

    Cache is reused when it covers the requested [start_date, end_date]; on
    miss the network call is made and the cache is rewritten.
    """
    cache = _cache_path(station_id)
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            cached = json.load(f)
        if (cached.get("start", "9999") <= start_date
                and cached.get("end", "0000") >= end_date):
            print(f"Using cache: {cache} ({len(cached['data'])} days)")
            return cached["data"]

    print(f"Fetching ACIS {station_id} {start_date} -> {end_date} ...")
    payload = {
        "sid": station_id,
        "sdate": start_date,
        "edate": end_date,
        "elems": [{"name": "maxt"}, {"name": "mint"}, {"name": "pcpn"}],
        "output": "json",
    }
    r = requests.post(ACIS_URL, json=payload, timeout=60)
    r.raise_for_status()
    raw = r.json().get("data", [])
    out = [
        {"date": d, "maxt": _parse_temp(maxt),
         "mint": _parse_temp(mint), "pcpn": _parse_pcpn(pcpn)}
        for d, maxt, mint, pcpn in raw
    ]
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as f:
        json.dump({"station": station_id, "start": start_date,
                   "end": end_date, "data": out}, f)
    print(f"Cached {len(out)} days to {cache}")
    return out
