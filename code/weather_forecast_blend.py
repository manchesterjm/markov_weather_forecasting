"""Inference-time blend of ML regime forecast with NWS forecast.

Backtests the linear-pool combiner P_blend = w * P_ml + (1-w) * P_nws over
EVAL_START..EVAL_END, picks the optimal w per horizon by mean Brier.

Run:
    cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_forecast_blend.py
"""

from __future__ import annotations

import math
import pickle
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from weather_regime_pkg import (HORIZONS, avg_temp, classify, doy,
                                estimate_p_heavy_given_wet, fetch_acis,
                                fetch_latest_nws_snapshot, nws_to_probs,
                                setup_utf8_stdout)

DB = Path(__file__).parent / "weather_data" / "weather.db"
MODEL_PATH = Path(__file__).parent / "weather_data" / "regime_classifiers.pkl"

EVAL_START = "2026-01-09"
EVAL_END = "2026-05-01"

N_STATES = 9
W_GRID = list(np.linspace(0.0, 1.0, 11))


def _brier(probs: np.ndarray, true_state: int) -> float:
    onehot = np.zeros(N_STATES)
    onehot[true_state] = 1.0
    return float(np.sum((probs - onehot) ** 2))


def _build_ml_features(rows: list[dict], i: int, doy_clim_temp: np.ndarray,
                       neighbors: dict[str, dict]) -> np.ndarray:
    r_t, r_tm1, r_tm2 = rows[i], rows[i - 1], rows[i - 2]
    d = doy(r_t["date"])
    avg_t = avg_temp(r_t)
    anom = avg_t - doy_clim_temp[d] if not math.isnan(doy_clim_temp[d]) else 0.0
    feat = [
        float(r_t["state"]), float(r_tm1["state"]), float(r_tm2["state"]),
        r_t["maxt"], r_t["mint"], avg_t,
        r_tm1["maxt"], r_tm1["mint"],
        r_t["pcpn"], r_tm1["pcpn"], r_tm2["pcpn"],
        sum(rows[j]["pcpn"] for j in range(i - 6, i + 1)),
        anom,
        math.sin(2 * math.pi * d / 365.25),
        math.cos(2 * math.pi * d / 365.25),
        float(int(r_t["date"][5:7])),
    ]
    for lookup in neighbors.values():
        nrow = lookup.get(r_t["date"])
        if nrow is None:
            feat.extend([np.nan, np.nan, np.nan])
        else:
            s = nrow.get("state")
            feat.extend([
                float(s) if s is not None else np.nan,
                nrow["maxt"] if nrow["maxt"] is not None else np.nan,
                nrow["pcpn"] if nrow["pcpn"] is not None else np.nan,
            ])
    return np.array([feat], dtype=float)


def _predict_ml(model, X: np.ndarray) -> np.ndarray:
    p = model.predict_proba(X)[0]
    full = np.zeros(N_STATES)
    for k, c in enumerate(model.classes_):
        full[int(c)] = p[k]
    return full


def load_setup(path: Path) -> tuple[dict, list[dict], dict[str, int],
                                    dict[str, dict], dict[str, dict], float]:
    print(f"Loading model from {path} ...")
    with open(path, "rb") as f:
        art = pickle.load(f)
    print(f"  Trained through {art['trained_through']}, "
          f"neighbors {art.get('neighbor_stations', [])}")

    rows = fetch_acis("KCOS")
    classify(rows, art["terciles"])
    rows_by_date = {r["date"]: r for r in rows}
    date_to_idx = {r["date"]: i for i, r in enumerate(rows)}

    neighbor_lookups: dict[str, dict] = {}
    for sid in art.get("neighbor_stations", []):
        nrows = fetch_acis(sid)
        n_terc = art["neighbor_terciles"].get(sid)
        if n_terc:
            classify(nrows, n_terc)
        neighbor_lookups[sid] = {r["date"]: r for r in nrows}

    train_rows = [r for r in rows if r["date"] <= art["trained_through"]]
    p_heavy = estimate_p_heavy_given_wet(train_rows)
    print(f"  Training climatology P(heavy|wet) = {p_heavy:.3f}")
    return art, rows, date_to_idx, rows_by_date, neighbor_lookups, p_heavy


def walk_eval_window(art: dict, rows: list[dict], date_to_idx: dict[str, int],
                     rows_by_date: dict[str, dict],
                     neighbor_lookups: dict[str, dict], p_heavy: float
                     ) -> dict[int, list[dict]]:
    """Collect blendable samples for each horizon over [EVAL_START, EVAL_END]."""
    con = sqlite3.connect(DB)
    eval_start = datetime.strptime(EVAL_START, "%Y-%m-%d").date()
    eval_end = datetime.strptime(EVAL_END, "%Y-%m-%d").date()
    samples: dict[int, list[dict]] = {h: [] for h in HORIZONS}

    cur_date = eval_start
    while cur_date <= eval_end:
        as_of = cur_date.isoformat()
        cur_date += timedelta(days=1)
        if as_of not in date_to_idx:
            continue
        i = date_to_idx[as_of]
        if i < 6:
            continue
        win = rows[i - 6:i + 1]
        if any(r["state"] is None for r in win):
            continue

        X = _build_ml_features(rows, i, art["doy_clim_temp"], neighbor_lookups)
        fetch_ts, nws = fetch_latest_nws_snapshot(con, as_of)
        if not fetch_ts:
            continue

        for h in HORIZONS:
            target_date = (datetime.strptime(as_of, "%Y-%m-%d").date()
                           + timedelta(days=h)).isoformat()
            actual = rows_by_date.get(target_date)
            if not actual or actual["state"] is None:
                continue
            nws_probs = nws_to_probs(nws.get(target_date), art["terciles"],
                                     target_date, p_heavy)
            if nws_probs is None:
                continue
            ml_probs = _predict_ml(art["models"][h], X)
            samples[h].append({
                "as_of": as_of, "target": target_date,
                "actual": actual["state"], "ml": ml_probs, "nws": nws_probs,
            })
    return samples


def score_horizon(samples: list[dict]) -> tuple[dict, list[tuple[float, float, float]]]:
    """Per-w Brier + Top-1, plus pure-ML / pure-NWS reference scores."""
    actuals = np.array([x["actual"] for x in samples])
    ml = np.stack([x["ml"] for x in samples])
    nws = np.stack([x["nws"] for x in samples])
    n = len(samples)

    ml_brier = float(np.mean([_brier(ml[k], actuals[k]) for k in range(n)]))
    nws_brier = float(np.mean([_brier(nws[k], actuals[k]) for k in range(n)]))
    ml_top1 = float(np.mean(np.argmax(ml, axis=1) == actuals))
    nws_top1 = float(np.mean(np.argmax(nws, axis=1) == actuals))

    grid: list[tuple[float, float, float]] = []
    best_w: float = W_GRID[0]
    best_brier = float("inf")
    for w in W_GRID:
        blend = w * ml + (1.0 - w) * nws
        br = float(np.mean([_brier(blend[k], actuals[k]) for k in range(n)]))
        top1 = float(np.mean(np.argmax(blend, axis=1) == actuals))
        grid.append((float(w), br, top1))
        if br < best_brier:
            best_brier = br
            best_w = float(w)

    blend = best_w * ml + (1.0 - best_w) * nws
    opt_top1 = float(np.mean(np.argmax(blend, axis=1) == actuals))
    return ({
        "n": n,
        "ml_brier": ml_brier, "nws_brier": nws_brier,
        "ml_top1": ml_top1, "nws_top1": nws_top1,
        "best_w": best_w, "best_brier": best_brier, "opt_top1": opt_top1,
    }, grid)


def print_horizon_table(h: int, summary: dict,
                        grid: list[tuple[float, float, float]]) -> None:
    print(f"\n  h={h}  (n={summary['n']} samples)")
    print(f"    {'w':<6s} {'Brier':>9s} {'Top-1':>7s}")
    print("    " + "-" * 24)
    print(f"    {'pure ML':<6s} {summary['ml_brier']:>9.4f} {100*summary['ml_top1']:>6.1f}%")
    print(f"    {'pure NWS':<7s} {summary['nws_brier']:>8.4f} {100*summary['nws_top1']:>6.1f}%")
    for w, br, top1 in grid:
        marker = " *" if w == summary["best_w"] else ""
        print(f"    {w:<6.1f} {br:>9.4f} {100*top1:>6.1f}%{marker}")
    print(f"\n    Best w={summary['best_w']:.1f}: "
          f"Brier={summary['best_brier']:.4f}, Top-1={100*summary['opt_top1']:.1f}%")
    print(f"    vs pure ML  -> Brier {summary['ml_brier']-summary['best_brier']:+.4f}, "
          f"Top-1 {100*(summary['opt_top1'] - summary['ml_top1']):+.1f}pp")
    print(f"    vs pure NWS -> Brier {summary['nws_brier']-summary['best_brier']:+.4f}, "
          f"Top-1 {100*(summary['opt_top1'] - summary['nws_top1']):+.1f}pp")


def main() -> None:
    setup_utf8_stdout()
    art, rows, date_to_idx, rows_by_date, neighbor_lookups, p_heavy = load_setup(MODEL_PATH)
    samples = walk_eval_window(art, rows, date_to_idx, rows_by_date,
                               neighbor_lookups, p_heavy)

    print("\n" + "=" * 84)
    print(f"Backtest window {EVAL_START} -> {EVAL_END}")
    print("=" * 84)
    for h in HORIZONS:
        s = samples[h]
        if not s:
            print(f"\n  h={h}: no usable samples")
            continue
        summary, grid = score_horizon(s)
        print_horizon_table(h, summary, grid)


if __name__ == "__main__":
    main()
