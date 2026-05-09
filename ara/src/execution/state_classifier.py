"""Daily-regime state classifier (DOY-relative tercile temperature + fixed
precipitation thresholds).

Implements the joint encoding s = 3 * tau + pi described in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

# Precipitation tier thresholds (inches)
PRECIP_DRY_MAX: float = 0.005
PRECIP_LIGHT_MAX: float = 0.10

# DOY climatology window
DOY_WINDOW: int = 31


@dataclass
class DailyRecord:
    """One day of station-level climate observations."""
    date: str       # ISO YYYY-MM-DD
    maxt: Optional[float]   # T_max in °F
    mint: Optional[float]   # T_min in °F
    pcpn: Optional[float]   # precipitation in inches
    state: Optional[int] = None  # 0..8 once classified


def doy(d: str) -> int:
    """Return day-of-year (1..366) from an ISO date string."""
    return datetime.strptime(d, "%Y-%m-%d").timetuple().tm_yday


def avg_temp(rec: DailyRecord) -> Optional[float]:
    """Mean of T_max and T_min, or None if either missing."""
    if rec.maxt is None or rec.mint is None:
        return None
    return 0.5 * (rec.maxt + rec.mint)


def build_doy_terciles(
    train_rows: List[DailyRecord],
    window: int = DOY_WINDOW,
) -> Dict[int, Tuple[Optional[float], Optional[float]]]:
    """Compute (q1/3, q2/3) of avg temperature per DOY using a centered DOY
    window over all training years.

    Returns dict mapping doy -> (lo_threshold, hi_threshold). Missing
    thresholds are returned as (None, None).
    """
    by_doy: Dict[int, List[float]] = {d: [] for d in range(1, 367)}
    for r in train_rows:
        t = avg_temp(r)
        if t is None:
            continue
        by_doy[doy(r.date)].append(t)

    half = window // 2
    out: Dict[int, Tuple[Optional[float], Optional[float]]] = {}
    for d in range(1, 367):
        bucket: List[float] = []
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


def precip_tier(p: Optional[float]) -> Optional[int]:
    """0 = dry (<= 0.005"), 1 = light (<= 0.10"), 2 = heavy (> 0.10")."""
    if p is None:
        return None
    if p <= PRECIP_DRY_MAX:
        return 0
    if p <= PRECIP_LIGHT_MAX:
        return 1
    return 2


def temp_tier(
    avg_t: Optional[float],
    thresholds: Tuple[Optional[float], Optional[float]],
) -> Optional[int]:
    """Bin avg temperature against (q1/3, q2/3) thresholds for the day's DOY.

    Returns 0 (cold), 1 (normal), or 2 (warm); None if thresholds or avg
    are unavailable.
    """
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


def classify(
    rows: List[DailyRecord],
    terciles: Dict[int, Tuple[Optional[float], Optional[float]]],
) -> List[DailyRecord]:
    """Assign each row's `state` field in place.

    state = 3 * temp_tier + precip_tier, in {0..8}, or None if either tier
    is unavailable.
    """
    for r in rows:
        avg_t = avg_temp(r)
        pi = precip_tier(r.pcpn)
        d = doy(r.date)
        tau = temp_tier(avg_t, terciles[d])
        r.state = (3 * tau + pi) if (tau is not None and pi is not None) else None
    return rows
