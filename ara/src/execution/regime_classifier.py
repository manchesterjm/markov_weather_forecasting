"""Calibrated probabilistic regime classifier (gradient-boosted ensemble +
isotonic post-calibration).

This is the novel modeling contribution of the paper: a per-horizon
HistGradientBoostingClassifier with multi-station tabular features, wrapped in
isotonic calibration via FrozenEstimator (sklearn 1.6+ idiom).
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator

from state_classifier import DailyRecord, avg_temp, doy  # type: ignore

# Categorical feature indices in the assembled X: state lags + month + neighbor states
CATEGORICAL_INDICES: List[int] = [0, 1, 2, 15, 16, 19, 22]

# Tuned hyperparameters (from RandomizedSearchCV)
HGB_PARAMS = dict(
    learning_rate=0.0156,
    max_depth=3,
    max_leaf_nodes=15,
    l2_regularization=10.0,
    min_samples_leaf=10,
    max_iter=600,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=10,
    random_state=42,
)


def build_features(
    rows: List[DailyRecord],
    doy_clim_temp: np.ndarray,
    neighbors: Dict[str, Dict[str, DailyRecord]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the (n_days, 25) feature matrix and the array of source-row
    indices `valid_idx` indicating which input rows produced each feature row.

    Skips rows that lack a complete 7-day KCOS history with contiguous dates.
    Missing neighbor data appears as NaN, exploiting HistGBM's native NaN
    handling.
    """
    feats: List[List[float]] = []
    valid_idx: List[int] = []
    for i in range(len(rows)):
        if i < 6:
            continue
        win = rows[i - 6 : i + 1]
        if any(r.state is None or r.maxt is None or r.mint is None or r.pcpn is None
               for r in win):
            continue
        # Contiguous-day check
        ok = True
        for k in range(1, len(win)):
            d_diff = (datetime.strptime(win[k].date, "%Y-%m-%d")
                      - datetime.strptime(win[k - 1].date, "%Y-%m-%d")).days
            if d_diff != 1:
                ok = False
                break
        if not ok:
            continue

        r_t, r_tm1, r_tm2 = rows[i], rows[i - 1], rows[i - 2]
        d = doy(r_t.date)
        mo = int(r_t.date[5:7])
        avg_t = avg_temp(r_t)
        anom = avg_t - doy_clim_temp[d] if not math.isnan(doy_clim_temp[d]) else 0.0

        row = [
            float(r_t.state),
            float(r_tm1.state),
            float(r_tm2.state),
            r_t.maxt, r_t.mint, avg_t,
            r_tm1.maxt, r_tm1.mint,
            r_t.pcpn, r_tm1.pcpn, r_tm2.pcpn,
            sum(rows[j].pcpn for j in range(i - 6, i + 1)),
            anom,
            math.sin(2 * math.pi * d / 365.25),
            math.cos(2 * math.pi * d / 365.25),
            float(mo),
        ]
        for sid, lookup in neighbors.items():
            nrow = lookup.get(r_t.date)
            if nrow is None:
                row.extend([np.nan, np.nan, np.nan])
            else:
                s = nrow.state
                row.extend([
                    float(s) if s is not None else np.nan,
                    nrow.maxt if nrow.maxt is not None else np.nan,
                    nrow.pcpn if nrow.pcpn is not None else np.nan,
                ])
        feats.append(row)
        valid_idx.append(i)
    return np.array(feats, dtype=float), np.array(valid_idx)


def train_calibrated_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    categorical_indices: List[int] = CATEGORICAL_INDICES,
) -> CalibratedClassifierCV:
    """Fit a base GBM on the training set, freeze it, and fit isotonic
    calibrators on the calibration set via 5-fold CV.

    Returns the calibrated classifier ready for predict_proba.
    """
    base = HistGradientBoostingClassifier(
        categorical_features=categorical_indices,
        **HGB_PARAMS,
    )
    base.fit(X_train, y_train)
    cal = CalibratedClassifierCV(FrozenEstimator(base), method="isotonic", cv=5)
    cal.fit(X_cal, y_cal)
    return cal


def predict_proba(
    classifier: CalibratedClassifierCV,
    X: np.ndarray,
    n_classes: int = 9,
) -> np.ndarray:
    """Return calibrated probabilities; expand to full n_classes width if
    the calibrator's training data lacked some classes."""
    p_partial = classifier.predict_proba(X)
    full = np.zeros((X.shape[0], n_classes))
    for k, c in enumerate(classifier.classes_):
        full[:, int(c)] = p_partial[:, k]
    return full
