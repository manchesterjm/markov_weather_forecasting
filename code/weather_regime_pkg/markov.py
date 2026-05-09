"""Markov-chain baseline: transition matrix fit, climatology fit,
stationary distribution, mixing-time analysis, and h-step prediction.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from .state_classifier import DOY_WINDOW, doy

LAPLACE_ALPHA: float = 0.5
N_STATES: int = 9


def fit_transitions(rows_train: list[dict],
                    alpha: float = LAPLACE_ALPHA
                    ) -> tuple[np.ndarray, int]:
    """9x9 row-stochastic transition matrix from contiguous day pairs with
    Laplace smoothing. Returns (M, n_pairs)."""
    counts = np.full((N_STATES, N_STATES), alpha, dtype=float)
    pairs = 0
    for a, b in zip(rows_train, rows_train[1:]):
        if a["state"] is None or b["state"] is None:
            continue
        if (datetime.strptime(b["date"], "%Y-%m-%d")
                - datetime.strptime(a["date"], "%Y-%m-%d")).days != 1:
            continue
        counts[a["state"], b["state"]] += 1
        pairs += 1
    M = counts / counts.sum(axis=1, keepdims=True)
    return M, pairs


def fit_climatology(rows_train: list[dict],
                    window: int = DOY_WINDOW) -> np.ndarray:
    """P(state | DOY) as a 366x9 row-stochastic matrix using a centered DOY
    window."""
    counts = np.full((366, N_STATES), LAPLACE_ALPHA, dtype=float)
    half = window // 2
    for r in rows_train:
        if r["state"] is None:
            continue
        d0 = doy(r["date"])
        for off in range(-half, half + 1):
            d = ((d0 - 1 + off) % 366) + 1
            counts[d - 1, r["state"]] += 1
    return counts / counts.sum(axis=1, keepdims=True)


def matrix_power(M: np.ndarray, n: int) -> np.ndarray:
    return np.linalg.matrix_power(M, n)


def predict_h_step(M: np.ndarray, current_state: int, h: int) -> np.ndarray:
    """h-step row distribution P(s_{t+h} | s_t = current_state)."""
    return np.linalg.matrix_power(M, h)[current_state]


def stationary_distribution(M: np.ndarray) -> np.ndarray:
    """Left eigenvector associated with eigenvalue 1, normalized to sum to 1."""
    eigvals, eigvecs = np.linalg.eig(M.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    pi_star = np.real(eigvecs[:, idx])
    return pi_star / pi_star.sum()


def mixing_time(M: np.ndarray, epsilon: float = 0.05) -> float:
    """Spectral-gap-based mixing time: log(epsilon) / log(|lambda_2|)."""
    eigvals = np.linalg.eigvals(M)
    abs_eigs = sorted(np.abs(eigvals), reverse=True)
    lam2 = abs_eigs[1]
    return math.log(epsilon) / math.log(lam2)


def total_variation_decay(M: np.ndarray,
                          horizons: list[int] | None = None
                          ) -> list[tuple[int, float]]:
    """[(h, max_i ||M^h_{i,:} - pi_star||_TV)] across horizons."""
    if horizons is None:
        horizons = [1, 2, 3, 5, 7, 14, 30]
    pi_star = stationary_distribution(M)
    out = []
    for h in horizons:
        Mh = np.linalg.matrix_power(M, h)
        max_tv = max(0.5 * np.sum(np.abs(Mh[i] - pi_star)) for i in range(N_STATES))
        out.append((h, float(max_tv)))
    return out
