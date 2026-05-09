"""Metrics + Markov/persistence/climatology baseline producer.

Provides multiclass Brier, ECE, reliability binning, top-k accuracy, log-loss,
and a horizon-evaluation helper used by the original Markov experiment.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from .markov import N_STATES
from .state_classifier import doy


def topk_correct(probs: np.ndarray, true_state: int) -> int:
    return int(np.argmax(probs) == true_state)


def brier(probs: np.ndarray, true_state: int) -> float:
    onehot = np.zeros(N_STATES)
    onehot[true_state] = 1.0
    return float(np.sum((probs - onehot) ** 2))


def logloss(probs: np.ndarray, true_state: int, eps: float = 1e-9) -> float:
    p = max(probs[true_state], eps)
    return -math.log(p)


def multiclass_brier(probs: np.ndarray,
                     y_true: np.ndarray,
                     n_classes: int = N_STATES) -> float:
    onehot = np.zeros((len(y_true), n_classes))
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def reliability_data(probs: np.ndarray,
                     y_true: np.ndarray,
                     n_bins: int = 10
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten (sample, class) into (predicted_prob, was_correct) pairs and
    bin by predicted probability. Returns (bin_x, bin_y, bin_n)."""
    n_samples, _ = probs.shape
    onehot = np.zeros_like(probs)
    onehot[np.arange(n_samples), y_true] = 1.0
    p_flat = probs.flatten()
    y_flat = onehot.flatten()
    bins = np.linspace(0, 1, n_bins + 1)
    bin_x: list[float] = []
    bin_y: list[float] = []
    bin_n: list[int] = []
    for k in range(n_bins):
        in_bin = (p_flat >= bins[k]) & (p_flat < bins[k + 1])
        if k == n_bins - 1:
            in_bin = (p_flat >= bins[k]) & (p_flat <= bins[k + 1])
        if in_bin.sum() > 0:
            bin_x.append(p_flat[in_bin].mean())
            bin_y.append(y_flat[in_bin].mean())
            bin_n.append(int(in_bin.sum()))
        else:
            bin_x.append((bins[k] + bins[k + 1]) / 2)
            bin_y.append(np.nan)
            bin_n.append(0)
    return np.array(bin_x), np.array(bin_y), np.array(bin_n)


def expected_calibration_error(probs: np.ndarray,
                               y_true: np.ndarray,
                               n_bins: int = 10) -> float:
    bx, by, bn = reliability_data(probs, y_true, n_bins)
    total = bn.sum()
    ece = 0.0
    for x, y, n in zip(bx, by, bn):
        if n > 0 and not math.isnan(y):
            ece += (n / total) * abs(x - y)
    return float(ece)


def evaluate(rows_test: list[dict], h: int, predictor) -> dict:
    """For each test row, call predictor(idx) -> probability vector and score.

    Skips rows where predictor returns None or where the +h target is missing
    or non-contiguous.
    """
    accs: list[int] = []
    briers: list[float] = []
    lls: list[float] = []
    for i, r in enumerate(rows_test):
        if i + h >= len(rows_test):
            break
        target = rows_test[i + h]
        if (datetime.strptime(target["date"], "%Y-%m-%d")
                - datetime.strptime(r["date"], "%Y-%m-%d")).days != h:
            continue
        if r["state"] is None or target["state"] is None:
            continue
        probs = predictor(i)
        if probs is None:
            continue
        accs.append(topk_correct(probs, target["state"]))
        briers.append(brier(probs, target["state"]))
        lls.append(logloss(probs, target["state"]))
    return {
        "n": len(accs),
        "acc": float(np.mean(accs)) if accs else float("nan"),
        "brier": float(np.mean(briers)) if briers else float("nan"),
        "logloss": float(np.mean(lls)) if lls else float("nan"),
    }


def baseline_predictions(rows: list[dict],
                         valid_idx: np.ndarray,
                         h: int,
                         M: np.ndarray,
                         clim: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probability vectors for Markov, persistence, climatology baselines on
    each row in valid_idx."""
    Mh = np.linalg.matrix_power(M, h)
    n = len(valid_idx)
    markov = np.zeros((n, N_STATES))
    persist = np.full((n, N_STATES), 1e-3)
    climprob = np.zeros((n, N_STATES))
    for j, i in enumerate(valid_idx):
        s = rows[i]["state"]
        if s is None:
            continue
        markov[j] = Mh[s]
        persist[j, s] = 1.0 - 1e-3 * (N_STATES - 1)
        ti = i + h
        if ti < len(rows):
            d = doy(rows[ti]["date"])
            climprob[j] = clim[d - 1]
    return markov, persist, climprob
