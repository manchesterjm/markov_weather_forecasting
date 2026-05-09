"""NWS soft probabilistic conversion + linear-pool blend with the ML model.

Implements the inference-time combiner that lifts h=1 top-1 accuracy from
50.4% (ML alone) to 66.1% on the 2026 backtest.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from state_classifier import doy  # type: ignore

N_STATES: int = 9

# Soft temperature-tier mass distribution (paper §5.4)
TEMP_MASS_TARGET: float = 0.80
TEMP_MASS_ADJACENT: float = 0.15
TEMP_MASS_FAR: float = 0.05


def estimate_p_heavy_given_wet(rows) -> float:
    """Climatological P(P > 0.10 | P > 0.005) from the training set."""
    n_wet = n_heavy = 0
    for r in rows:
        if r.pcpn is None:
            continue
        if r.pcpn > 0.005:
            n_wet += 1
            if r.pcpn > 0.10:
                n_heavy += 1
    return n_heavy / max(n_wet, 1)


def _temp_tier_inferred(
    avg_t_forecast: Optional[float],
    thresholds: Tuple[Optional[float], Optional[float]],
) -> Optional[int]:
    """Hard-bin the forecast avg temp against the day's DOY thresholds."""
    if avg_t_forecast is None:
        return None
    lo, hi = thresholds
    if lo is None or hi is None:
        return None
    if avg_t_forecast < lo:
        return 0
    if avg_t_forecast < hi:
        return 1
    return 2


def nws_to_probs(
    forecast_tmax: Optional[float],
    forecast_tmin: Optional[float],
    forecast_pop: Optional[float],
    target_date: str,
    terciles: Dict[int, Tuple[Optional[float], Optional[float]]],
    p_heavy_given_wet: float,
) -> Optional[np.ndarray]:
    """Convert one day of NWS forecast (Tmax, Tmin, max-of-day-and-night PoP)
    into a 9-state probability vector via a soft temperature spread crossed
    with a PoP-driven precipitation split.

    Returns None if any input is missing.
    """
    if forecast_tmax is None or forecast_tmin is None or forecast_pop is None:
        return None
    avg = 0.5 * (forecast_tmax + forecast_tmin)
    inferred = _temp_tier_inferred(avg, terciles[doy(target_date)])
    if inferred is None:
        return None

    # Soft temperature mass
    temp_p = np.zeros(3)
    for t in range(3):
        if t == inferred:
            temp_p[t] = TEMP_MASS_TARGET
        elif abs(t - inferred) == 1:
            temp_p[t] = TEMP_MASS_ADJACENT
        else:
            temp_p[t] = TEMP_MASS_FAR
    temp_p /= temp_p.sum()

    # Precip from PoP and climatology
    precip_p = np.array([
        1.0 - forecast_pop,
        forecast_pop * (1.0 - p_heavy_given_wet),
        forecast_pop * p_heavy_given_wet,
    ])

    # Joint product, then re-normalize
    probs = np.zeros(N_STATES)
    for t in range(3):
        for p in range(3):
            probs[t * 3 + p] = temp_p[t] * precip_p[p]
    probs /= probs.sum()
    return probs


def blend(
    p_ml: np.ndarray,
    p_nws: np.ndarray,
    w: float,
) -> np.ndarray:
    """Linear-pool combine the ML and NWS 9-state probability vectors with
    scalar weight w in [0, 1]."""
    return w * p_ml + (1.0 - w) * p_nws


def search_best_w(
    samples: List[Dict],
    grid: List[float] | None = None,
) -> Tuple[float, float]:
    """Grid search for the w that minimizes mean Brier on a list of samples,
    each having keys {'ml': p_ml, 'nws': p_nws, 'actual': true_state}.

    Returns (best_w, best_mean_brier).
    """
    if grid is None:
        grid = list(np.linspace(0.0, 1.0, 11))
    best_w, best_mean = None, float("inf")
    for w in grid:
        briers = []
        for s in samples:
            p = blend(s["ml"], s["nws"], w)
            onehot = np.zeros(N_STATES)
            onehot[s["actual"]] = 1.0
            briers.append(float(np.sum((p - onehot) ** 2)))
        m = float(np.mean(briers))
        if m < best_mean:
            best_mean, best_w = m, w
    return best_w, best_mean
