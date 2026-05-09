"""NWS-side helpers: snapshot fetch, soft 9-state probability conversion,
linear-pool blend with ML, optimal weight search.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Optional

import numpy as np

from .markov import N_STATES
from .state_classifier import (PRECIP_DRY_MAX, PRECIP_LIGHT_MAX, doy,
                               temp_tier)

TEMP_MASS_TARGET: float = 0.80
TEMP_MASS_ADJACENT: float = 0.15
TEMP_MASS_FAR: float = 0.05

POP_DRY_MAX: int = 30
POP_HEAVY_MIN: int = 70


def estimate_p_heavy_given_wet(rows: list[dict]) -> float:
    """Climatological P(precip > PRECIP_LIGHT_MAX | precip > PRECIP_DRY_MAX)."""
    n_wet = n_heavy = 0
    for r in rows:
        if r["pcpn"] is None:
            continue
        if r["pcpn"] > PRECIP_DRY_MAX:
            n_wet += 1
            if r["pcpn"] > PRECIP_LIGHT_MAX:
                n_heavy += 1
    return n_heavy / max(n_wet, 1)


def fetch_latest_nws_snapshot(con: sqlite3.Connection,
                              as_of_date: str
                              ) -> tuple[Optional[str], dict[str, dict]]:
    """Latest forecast_snapshots row issued on as_of_date (UTC), grouped by
    local target date. Returns (fetch_time, by_date) or (None, {})."""
    cur = con.cursor()
    cur.execute(
        "SELECT MAX(fetch_time) FROM forecast_snapshots WHERE fetch_time LIKE ?",
        (f"{as_of_date}%",),
    )
    fetch = cur.fetchone()[0]
    if not fetch:
        return None, {}
    cur.execute(
        "SELECT period_name, is_daytime, forecast_time, temperature, "
        "precipitation_probability, short_forecast "
        "FROM forecast_snapshots WHERE fetch_time=? ORDER BY forecast_time",
        (fetch,),
    )
    by_date: dict[str, dict] = {}
    for _period, is_day, ft_str, temp, pop, short in cur.fetchall():
        ft = datetime.fromisoformat(ft_str)
        d = ft.date().isoformat()
        bd = by_date.setdefault(d, {"highs": [], "lows": [], "pops": [], "shorts": []})
        if is_day and temp is not None:
            bd["highs"].append(temp)
        elif not is_day and temp is not None:
            bd["lows"].append(temp)
        if pop is not None:
            bd["pops"].append(pop)
        bd["shorts"].append(short)
    return fetch, by_date


def pop_to_tier(max_pop_pct: float) -> int:
    """Hard-bin a max-of-day-and-night PoP percentage into 0/1/2."""
    if max_pop_pct < POP_DRY_MAX:
        return 0
    if max_pop_pct < POP_HEAVY_MIN:
        return 1
    return 2


def _temp_soft_mass(inferred: int) -> np.ndarray:
    temp_p = np.zeros(3)
    for t in range(3):
        if t == inferred:
            temp_p[t] = TEMP_MASS_TARGET
        elif abs(t - inferred) == 1:
            temp_p[t] = TEMP_MASS_ADJACENT
        else:
            temp_p[t] = TEMP_MASS_FAR
    return temp_p / temp_p.sum()


def nws_to_probs(nws_day: Optional[dict],
                 terciles: dict,
                 target_date_iso: str,
                 p_heavy_given_wet: float
                 ) -> Optional[np.ndarray]:
    """Convert one day's NWS snapshot row into a 9-state probability vector.

    `nws_day` is the dict produced by fetch_latest_nws_snapshot. Returns None
    if the snapshot lacks the highs/lows/pops needed for the conversion or if
    the inferred temp tier can't be computed.
    """
    if not nws_day or not nws_day["highs"] or not nws_day["lows"] or not nws_day["pops"]:
        return None
    tmax = max(nws_day["highs"])
    tmin = min(nws_day["lows"])
    avg = 0.5 * (tmax + tmin)
    max_pop = max(nws_day["pops"]) / 100.0

    inferred = temp_tier(avg, terciles[doy(target_date_iso)])
    if inferred is None:
        return None

    temp_p = _temp_soft_mass(inferred)
    precip_p = np.array([
        1.0 - max_pop,
        max_pop * (1.0 - p_heavy_given_wet),
        max_pop * p_heavy_given_wet,
    ])
    probs = np.zeros(N_STATES)
    for t in range(3):
        for p in range(3):
            probs[t * 3 + p] = temp_p[t] * precip_p[p]
    probs /= probs.sum()
    return probs


def blend(p_ml: np.ndarray, p_nws: np.ndarray, w: float) -> np.ndarray:
    """Linear-pool combine two 9-state vectors with scalar weight w in [0, 1]."""
    return w * p_ml + (1.0 - w) * p_nws


def search_best_w(samples: list[dict],
                  grid: list[float] | None = None
                  ) -> tuple[float, float]:
    """Grid search for w minimizing mean Brier on samples
    [{ml, nws, actual}, ...]. Returns (best_w, best_mean_brier)."""
    if grid is None:
        grid = list(np.linspace(0.0, 1.0, 11))
    best_w: float = grid[0]
    best_mean = float("inf")
    for w in grid:
        briers: list[float] = []
        for s in samples:
            p = blend(s["ml"], s["nws"], w)
            onehot = np.zeros(N_STATES)
            onehot[s["actual"]] = 1.0
            briers.append(float(np.sum((p - onehot) ** 2)))
        m = float(np.mean(briers))
        if m < best_mean:
            best_mean, best_w = m, w
    return best_w, best_mean
