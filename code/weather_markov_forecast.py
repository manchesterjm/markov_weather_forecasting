"""Markov-baseline diagnostic for the KCOS regime forecast.

Trains a 9x9 transition matrix on pre-2023 ACIS data, prints the matrix and
state distribution, then backtests Markov vs persistence vs climatology on
2023-2025. McNemar test compares Markov vs persistence at h in {1, 3, 7}.

Run:
    cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_markov_forecast.py
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from weather_regime_pkg import (HORIZONS, STATE_LABELS, build_doy_terciles,
                                classify, doy, evaluate, fetch_acis,
                                fit_climatology, fit_transitions, matrix_power,
                                setup_utf8_stdout)

TRAIN_END = "2022-12-31"
TEST_START = "2023-01-01"
TEST_END = "2025-12-31"


def _split(rows: list[dict], train_end: str, test_start: str, test_end: str
           ) -> tuple[list[dict], list[dict]]:
    train = [r for r in rows if r["date"] <= train_end]
    test = [r for r in rows if test_start <= r["date"] <= test_end]
    return train, test


def _fmt_pct(x: float) -> str:
    return "  N/A" if math.isnan(x) else f"{100*x:5.1f}%"


def _fmt_num(x: float, w: int = 6) -> str:
    return f"{'N/A':>{w}}" if math.isnan(x) else f"{x:{w}.4f}"


def _print_state_distribution(train: list[dict]) -> None:
    states = [r["state"] for r in train if r["state"] is not None]
    counts = np.bincount(states, minlength=9)
    print("\nTraining state distribution:")
    for s, c in enumerate(counts):
        print(f"  {STATE_LABELS[s]:12s} {c:5d}  ({100*c/len(states):5.2f}%)")


def _print_transition_matrix(M: np.ndarray) -> None:
    print("\nTransition matrix P(j|i)  (rows = from, cols = to):")
    print("         " + "  ".join(f"{lbl:>10s}" for lbl in STATE_LABELS))
    for i in range(9):
        print(f"  {STATE_LABELS[i]:6s} | "
              + "  ".join(f"{M[i, j]:10.3f}" for j in range(9)))


def _row_metrics_line(model: str, h: int, m: dict) -> str:
    return (f"{model:<14} {h:>8d} {m['n']:>6d} {_fmt_pct(m['acc']):>11s} "
            f"{_fmt_num(m['brier']):>8s} {_fmt_num(m['logloss']):>9s}")


def _backtest(test: list[dict], M: np.ndarray, clim: np.ndarray) -> None:
    M_pow = {h: matrix_power(M, h) for h in HORIZONS}

    print("\n" + "=" * 76)
    print("Backtest results on test set (2023-01-01 to 2025-12-31)")
    print("=" * 76)
    print(f"{'Model':<14} {'Horizon':>8} {'N':>6} {'Top-1 Acc':>11} "
          f"{'Brier':>8} {'LogLoss':>9}")
    print("-" * 76)

    for h in HORIZONS:
        Mh = M_pow[h]

        def markov_pred(idx: int, _Mh: np.ndarray = Mh) -> np.ndarray | None:
            s = test[idx]["state"]
            return None if s is None else _Mh[s]

        def pers_pred(idx: int, _eps: float = 1e-3) -> np.ndarray | None:
            s = test[idx]["state"]
            if s is None:
                return None
            v = np.full(9, _eps)
            v[s] = 1.0 - _eps * 8
            return v

        def clim_pred(idx: int, _h: int = h) -> np.ndarray | None:
            target_idx = idx + _h
            if target_idx >= len(test):
                return None
            return clim[doy(test[target_idx]["date"]) - 1]

        for label, pred in (("Markov", markov_pred),
                            ("Persistence", pers_pred),
                            ("Climatology", clim_pred)):
            m = evaluate(test, h, pred)
            print(_row_metrics_line(label, h, m))
        print()


def _mcnemar(test: list[dict], M: np.ndarray) -> None:
    M_pow = {h: matrix_power(M, h) for h in HORIZONS}
    print("=" * 76)
    print("McNemar test: Markov vs Persistence (top-1 correctness)")
    print("=" * 76)
    for h in HORIZONS:
        mh = M_pow[h]
        b = c = 0
        for i, r in enumerate(test):
            if i + h >= len(test):
                break
            tgt = test[i + h]
            if r["state"] is None or tgt["state"] is None:
                continue
            if (datetime.strptime(tgt["date"], "%Y-%m-%d")
                    - datetime.strptime(r["date"], "%Y-%m-%d")).days != h:
                continue
            m_pred = int(np.argmax(mh[r["state"]]))
            p_pred = r["state"]
            t = tgt["state"]
            if m_pred == t and p_pred != t:
                b += 1
            elif p_pred == t and m_pred != t:
                c += 1
        if b + c == 0:
            print(f"  h={h}: no discordant pairs")
            continue
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p = math.erfc(math.sqrt(chi2 / 2))
        sign = "Markov better" if b > c else "Persistence better"
        print(f"  h={h}: b={b} c={c} chi2={chi2:.2f} p={p:.4f}  ({sign})")


def main() -> None:
    setup_utf8_stdout()
    rows = fetch_acis()
    print(f"Total ACIS records: {len(rows)}")
    n_complete = sum(
        1 for r in rows
        if r["maxt"] is not None and r["mint"] is not None and r["pcpn"] is not None
    )
    print(f"Complete records: {n_complete} / {len(rows)} "
          f"({100*n_complete/len(rows):.1f}%)")

    train, test = _split(rows, TRAIN_END, TEST_START, TEST_END)
    print(f"Train: {train[0]['date']} .. {train[-1]['date']} ({len(train)} days)")
    print(f"Test:  {test[0]['date']} .. {test[-1]['date']} ({len(test)} days)")

    print("\nBuilding DOY temp terciles (training data only) ...")
    terciles = build_doy_terciles(train)
    classify(train, terciles)
    classify(test, terciles)
    _print_state_distribution(train)

    M, pairs = fit_transitions(train)
    print(f"\nTransition matrix fit on {pairs} contiguous pairs.")
    _print_transition_matrix(M)
    clim = fit_climatology(train)

    _backtest(test, M, clim)
    _mcnemar(test, M)


if __name__ == "__main__":
    main()
