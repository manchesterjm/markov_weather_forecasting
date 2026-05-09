"""Markov-chain baseline: transition matrix fit, stationary distribution,
mixing-time analysis.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import List, Tuple

import numpy as np

from state_classifier import DailyRecord  # type: ignore

# Smoothing constant
LAPLACE_ALPHA: float = 0.5
N_STATES: int = 9


def fit_transitions(
    train_rows: List[DailyRecord],
    alpha: float = LAPLACE_ALPHA,
) -> Tuple[np.ndarray, int]:
    """Estimate the 9x9 row-stochastic transition matrix M from contiguous
    day pairs in the training set with Laplace smoothing.

    Returns (M, n_pairs).
    """
    counts = np.full((N_STATES, N_STATES), alpha, dtype=float)
    pairs = 0
    for a, b in zip(train_rows, train_rows[1:]):
        if a.state is None or b.state is None:
            continue
        # require contiguous days
        if (datetime.strptime(b.date, "%Y-%m-%d")
                - datetime.strptime(a.date, "%Y-%m-%d")).days != 1:
            continue
        counts[a.state, b.state] += 1
        pairs += 1
    M = counts / counts.sum(axis=1, keepdims=True)
    return M, pairs


def stationary_distribution(M: np.ndarray) -> np.ndarray:
    """Return the unique stationary distribution of M (left eigenvector
    associated with eigenvalue 1)."""
    eigvals, eigvecs = np.linalg.eig(M.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    pi_star = np.real(eigvecs[:, idx])
    return pi_star / pi_star.sum()


def mixing_time(
    M: np.ndarray,
    epsilon: float = 0.05,
) -> float:
    """Spectral-gap-based mixing time t_mix(epsilon) = log(epsilon)/log(|lam2|).
    """
    eigvals = np.linalg.eigvals(M)
    abs_eigs = sorted(np.abs(eigvals), reverse=True)
    lam2 = abs_eigs[1]
    return math.log(epsilon) / math.log(lam2)


def total_variation_decay(
    M: np.ndarray,
    horizons: List[int] | None = None,
) -> List[Tuple[int, float]]:
    """Return [(h, max_i ||M^h_{i,:} - pi_star||_TV)] across horizons."""
    if horizons is None:
        horizons = [1, 2, 3, 5, 7, 14, 30]
    pi_star = stationary_distribution(M)
    out = []
    for h in horizons:
        Mh = np.linalg.matrix_power(M, h)
        max_tv = max(0.5 * np.sum(np.abs(Mh[i] - pi_star)) for i in range(N_STATES))
        out.append((h, max_tv))
    return out


def predict_h_step(M: np.ndarray, current_state: int, h: int) -> np.ndarray:
    """Return the h-step row distribution P(s_{t+h} | s_t = current_state)."""
    Mh = np.linalg.matrix_power(M, h)
    return Mh[current_state]
