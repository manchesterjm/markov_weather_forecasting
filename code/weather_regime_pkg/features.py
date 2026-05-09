"""Feature engineering for the regime-ML forecaster.

build_features() produces a (n_samples, n_features) matrix with the categorical
indices needed by HistGradientBoostingClassifier; targets_for_horizon() yields
the y vector + validity mask per horizon; split_by_date() yields train/val/test
boolean masks.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from .state_classifier import avg_temp, doy


def doy_climatology_temp(rows_train_classified: list[dict]) -> np.ndarray:
    """Mean avg-temp per DOY (1..366), as a length-367 array (index 0 unused).
    Returns NaN for DOYs with no training data."""
    sums = np.zeros(367)
    counts = np.zeros(367, dtype=int)
    for r in rows_train_classified:
        t = avg_temp(r)
        if t is None:
            continue
        d = doy(r["date"])
        sums[d] += t
        counts[d] += 1
    means = np.where(counts > 0, sums / np.where(counts == 0, 1, counts), np.nan)
    means[0] = np.nan
    return means


def build_features(rows: list[dict],
                   doy_clim_temp: np.ndarray,
                   neighbors: dict[str, dict[str, dict]] | None = None
                   ) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    """Build the (X, valid_idx, cat_indices, feature_names) tuple.

    For each row whose 7-day history is contiguous and complete, emits a
    feature vector of:
      0     KCOS state_t                 (categorical 0..8)
      1     KCOS state_t-1               (categorical 0..8)
      2     KCOS state_t-2               (categorical 0..8)
      3..7  KCOS Tmax/Tmin/avg/lag temps
      8..11 KCOS precip + 7-day sum
      12    KCOS Tmax_anom_t
      13/14 doy_sin / doy_cos
      15    month                        (categorical 1..12)
      16+   per-neighbor (state_t, Tmax_t, precip_t) — categorical at base+0

    Missing neighbor data is encoded as NaN (HistGBM handles natively).
    """
    feats: list[list[float]] = []
    valid_idx: list[int] = []
    base_cat = [0, 1, 2, 15]
    feature_names = [
        "KCOS_state_t", "KCOS_state_t-1", "KCOS_state_t-2",
        "KCOS_Tmax_t", "KCOS_Tmin_t", "KCOS_avg_t",
        "KCOS_Tmax_t-1", "KCOS_Tmin_t-1",
        "KCOS_precip_t", "KCOS_precip_t-1", "KCOS_precip_t-2",
        "KCOS_precip_sum_7d", "KCOS_Tmax_anom_t",
        "doy_sin", "doy_cos", "month",
    ]
    cat_indices = list(base_cat)
    neighbor_list = neighbors or {}
    base = len(feature_names)
    for sid in neighbor_list:
        feature_names.extend([f"{sid}_state_t", f"{sid}_Tmax_t", f"{sid}_precip_t"])
        cat_indices.append(base)
        base += 3

    n_rows = len(rows)
    for i in range(n_rows):
        if i < 6:
            continue
        win = rows[i - 6:i + 1]
        if any(r["state"] is None or r["maxt"] is None or r["mint"] is None
               or r["pcpn"] is None for r in win):
            continue
        contiguous = True
        for k in range(1, len(win)):
            d_diff = (datetime.strptime(win[k]["date"], "%Y-%m-%d")
                      - datetime.strptime(win[k - 1]["date"], "%Y-%m-%d")).days
            if d_diff != 1:
                contiguous = False
                break
        if not contiguous:
            continue

        r_t = rows[i]
        r_tm1 = rows[i - 1]
        r_tm2 = rows[i - 2]
        d = doy(r_t["date"])
        mo = int(r_t["date"][5:7])
        avg_t = avg_temp(r_t)
        anom = (avg_t - doy_clim_temp[d]) if not math.isnan(doy_clim_temp[d]) else 0.0
        row_feats = [
            float(r_t["state"]),
            float(r_tm1["state"]),
            float(r_tm2["state"]),
            r_t["maxt"], r_t["mint"], avg_t,
            r_tm1["maxt"], r_tm1["mint"],
            r_t["pcpn"], r_tm1["pcpn"], r_tm2["pcpn"],
            sum(rows[j]["pcpn"] for j in range(i - 6, i + 1)),
            anom,
            math.sin(2 * math.pi * d / 365.25),
            math.cos(2 * math.pi * d / 365.25),
            float(mo),
        ]
        for sid, lookup in neighbor_list.items():
            nrow = lookup.get(r_t["date"])
            if nrow is None:
                row_feats.extend([np.nan, np.nan, np.nan])
            else:
                s = nrow.get("state")
                row_feats.extend([
                    float(s) if s is not None else np.nan,
                    nrow["maxt"] if nrow["maxt"] is not None else np.nan,
                    nrow["pcpn"] if nrow["pcpn"] is not None else np.nan,
                ])
        feats.append(row_feats)
        valid_idx.append(i)

    return (np.array(feats, dtype=float), np.array(valid_idx),
            cat_indices, feature_names)


def targets_for_horizon(rows: list[dict],
                        valid_idx: np.ndarray,
                        h: int) -> tuple[np.ndarray, np.ndarray]:
    """For each row in valid_idx, return (y, mask) where y[j] is the state at
    index+h and mask[j] is True iff that target exists and is contiguous."""
    y = np.full(len(valid_idx), -1, dtype=int)
    mask = np.zeros(len(valid_idx), dtype=bool)
    for j, i in enumerate(valid_idx):
        ti = i + h
        if ti >= len(rows):
            continue
        if rows[ti]["state"] is None:
            continue
        d_diff = (datetime.strptime(rows[ti]["date"], "%Y-%m-%d")
                  - datetime.strptime(rows[i]["date"], "%Y-%m-%d")).days
        if d_diff != h:
            continue
        y[j] = rows[ti]["state"]
        mask[j] = True
    return y, mask


def split_by_date(rows: list[dict],
                  valid_idx: np.ndarray,
                  train_end: str,
                  val_start: str,
                  val_end: str,
                  test_start: str | None,
                  test_end: str | None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean masks (train, val, test) over valid_idx by date string compare.

    Pass test_start=None or test_end=None to obtain an all-False test mask
    (production mode)."""
    train_mask = np.array([rows[i]["date"] <= train_end for i in valid_idx])
    val_mask = np.array([val_start <= rows[i]["date"] <= val_end for i in valid_idx])
    if test_start is None or test_end is None:
        test_mask = np.zeros(len(valid_idx), dtype=bool)
    else:
        test_mask = np.array([test_start <= rows[i]["date"] <= test_end for i in valid_idx])
    return train_mask, val_mask, test_mask
