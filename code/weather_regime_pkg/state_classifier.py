"""Daily-regime state classifier.

State encoding: s = 3 * temp_tier + precip_tier in {0..8}, with temp tiers
defined by DOY-relative terciles (DOY_WINDOW-day centered window) and precip
tiers by fixed thresholds (PRECIP_DRY_MAX, PRECIP_LIGHT_MAX).

Rows are dicts with keys {"date", "maxt", "mint", "pcpn"}; classify() adds a
"state" key in place.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np

PRECIP_DRY_MAX: float = 0.005
PRECIP_LIGHT_MAX: float = 0.10
DOY_WINDOW: int = 31

STATE_LABELS = [
    f"{t}-{p}"
    for t in ("cold", "norm", "warm")
    for p in ("dry", "light", "heavy")
]


def doy(date_str: str) -> int:
    """Day-of-year (1..366). Feb 29 collapses to its own bucket."""
    return datetime.strptime(date_str, "%Y-%m-%d").timetuple().tm_yday


def avg_temp(row) -> Optional[float]:
    """Mean of maxt and mint, or None if either is missing.

    Accepts dict rows or any object exposing maxt/mint attributes.
    """
    maxt = row["maxt"] if isinstance(row, dict) else row.maxt
    mint = row["mint"] if isinstance(row, dict) else row.mint
    if maxt is None or mint is None:
        return None
    return 0.5 * (maxt + mint)


def precip_tier(p: Optional[float]) -> Optional[int]:
    """0=dry, 1=light, 2=heavy, or None if missing."""
    if p is None:
        return None
    if p <= PRECIP_DRY_MAX:
        return 0
    if p <= PRECIP_LIGHT_MAX:
        return 1
    return 2


def temp_tier(avg_t: Optional[float],
              thresholds: tuple[Optional[float], Optional[float]]
              ) -> Optional[int]:
    """0=cold, 1=normal, 2=warm against (q1/3, q2/3) DOY thresholds."""
    if avg_t is None:
        return None
    lo, hi = thresholds
    if lo is None or hi is None:
        return None
    if avg_t < lo:
        return 0
    if avg_t < hi:
        return 1
    return 2


def build_doy_terciles(rows_train: list[dict],
                       window: int = DOY_WINDOW
                       ) -> dict[int, tuple[Optional[float], Optional[float]]]:
    """For each DOY (1..366) compute (33rd, 67th) percentile of avg temp using
    a centered DOY window across all training years."""
    by_doy: dict[int, list[float]] = {d: [] for d in range(1, 367)}
    for r in rows_train:
        t = avg_temp(r)
        if t is None:
            continue
        by_doy[doy(r["date"])].append(t)

    half = window // 2
    out: dict[int, tuple[Optional[float], Optional[float]]] = {}
    for d in range(1, 367):
        bucket: list[float] = []
        for off in range(-half, half + 1):
            dd = ((d - 1 + off) % 366) + 1
            bucket.extend(by_doy[dd])
        if not bucket:
            out[d] = (None, None)
            continue
        arr = np.array(bucket)
        out[d] = (float(np.percentile(arr, 33.33)),
                  float(np.percentile(arr, 66.67)))
    return out


def classify(rows: list[dict],
             terciles: dict[int, tuple[Optional[float], Optional[float]]]
             ) -> list[dict]:
    """Assign each row's "state" key in place.

    state = 3 * temp_tier + precip_tier in {0..8}, or None if either tier is
    missing or DOY thresholds are unavailable.
    """
    for r in rows:
        t = avg_temp(r)
        p = precip_tier(r["pcpn"])
        d = doy(r["date"])
        tt = temp_tier(t, terciles[d])
        if tt is None or p is None:
            r["state"] = None
        else:
            r["state"] = tt * 3 + p
    return rows
