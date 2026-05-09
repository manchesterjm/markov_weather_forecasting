"""Live ML forecast: predict 1/3/7 days from yesterday's state, compare to NWS.

Loads the production calibrated regime classifier (falling back to the
test-evaluated artifact), predicts h in {1, 3, 7}, and prints the latest NWS
6-day forecast side by side.

Run:
    cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_forecast_now.py
"""

from __future__ import annotations

import math
import pickle
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from weather_regime_pkg import (POP_DRY_MAX, POP_HEAVY_MIN, STATE_LABELS,
                                avg_temp, classify, doy, fetch_acis,
                                setup_utf8_stdout, temp_tier)

DB = Path(__file__).parent / "weather_data" / "weather.db"
PROD_MODEL = Path(__file__).parent / "weather_data" / "regime_classifiers_production.pkl"
TEST_MODEL = Path(__file__).parent / "weather_data" / "regime_classifiers.pkl"
MODEL_PATH = PROD_MODEL if PROD_MODEL.exists() else TEST_MODEL


def _label(s: int | None) -> str:
    return STATE_LABELS[s] if s is not None else "n/a"


def load_artifact(path: Path) -> dict:
    print(f"Loading model from {path} ...")
    with open(path, "rb") as f:
        art = pickle.load(f)
    print(f"  Trained through {art['trained_through']}, "
          f"calibrated on {art['calibration_window']}, "
          f"horizons {art['horizons']}")
    return art


def load_kcos_and_neighbors(art: dict) -> tuple[list[dict], dict[str, dict]]:
    rows = fetch_acis("KCOS")
    classify(rows, art["terciles"])
    neighbor_lookups: dict[str, dict] = {}
    for sid in art.get("neighbor_stations", []):
        nrows = fetch_acis(sid)
        n_terc = art["neighbor_terciles"].get(sid)
        if n_terc:
            classify(nrows, n_terc)
        neighbor_lookups[sid] = {r["date"]: r for r in nrows}
    return rows, neighbor_lookups


def find_anchor_index(rows: list[dict]) -> int | None:
    """Last fully observed day with a complete contiguous 7-day window."""
    for i in range(len(rows) - 1, 5, -1):
        win = rows[i - 6:i + 1]
        if any(r["state"] is None for r in win):
            continue
        contiguous = all(
            (datetime.strptime(win[k]["date"], "%Y-%m-%d")
             - datetime.strptime(win[k - 1]["date"], "%Y-%m-%d")).days == 1
            for k in range(1, len(win))
        )
        if contiguous:
            return i
    return None


def build_feature_row(rows: list[dict], i: int, doy_clim_temp: np.ndarray,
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


def predict_horizons(art: dict, X: np.ndarray) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for h in art["horizons"]:
        clf = art["models"][h]
        p = clf.predict_proba(X)[0]
        full = np.zeros(9)
        for k, c in enumerate(clf.classes_):
            full[int(c)] = p[k]
        out[h] = full
    return out


def fetch_nws_today(con: sqlite3.Connection
                    ) -> tuple[str | None, dict[str, dict]]:
    cur = con.cursor()
    today = date.today().isoformat()
    cur.execute(
        "SELECT MAX(fetch_time) FROM forecast_snapshots WHERE fetch_time LIKE ?",
        (f"{today}%",),
    )
    fetch = cur.fetchone()[0]
    if not fetch:
        cur.execute("SELECT MAX(fetch_time) FROM forecast_snapshots")
        fetch = cur.fetchone()[0]
    cur.execute(
        "SELECT period_name, is_daytime, forecast_time, temperature, "
        "precipitation_probability, short_forecast "
        "FROM forecast_snapshots WHERE fetch_time=? ORDER BY forecast_time",
        (fetch,),
    )
    by_date: dict[str, dict] = {}
    for period, is_day, ft_str, temp, pop, short in cur.fetchall():
        ft = datetime.fromisoformat(ft_str)
        d = ft.date().isoformat()
        bd = by_date.setdefault(d, {"highs": [], "lows": [], "pops": [],
                                    "shorts": [], "periods": []})
        if is_day and temp is not None:
            bd["highs"].append(temp)
        elif not is_day and temp is not None:
            bd["lows"].append(temp)
        if pop is not None:
            bd["pops"].append(pop)
        bd["shorts"].append(short)
        bd["periods"].append(period)
    return fetch, by_date


def _pop_to_tier(max_pop: float | None) -> int | None:
    if max_pop is None:
        return None
    if max_pop < POP_DRY_MAX:
        return 0
    if max_pop < POP_HEAVY_MIN:
        return 1
    return 2


def classify_nws_day(nws_day: dict | None, terciles: dict, target_date: str
                     ) -> tuple[int | None, Any, Any, Any]:
    if not nws_day or not nws_day["highs"] or not nws_day["lows"] or not nws_day["pops"]:
        return None, None, None, None
    tmax = max(nws_day["highs"])
    tmin = min(nws_day["lows"])
    avg_t = 0.5 * (tmax + tmin)
    tt = temp_tier(avg_t, terciles[doy(target_date)])
    max_pop = max(nws_day["pops"])
    pt = _pop_to_tier(max_pop)
    state = (tt * 3 + pt) if (tt is not None and pt is not None) else None
    return state, tmax, tmin, max_pop


def print_anchor(rows: list[dict], t_idx: int) -> None:
    r = rows[t_idx]
    print(f"\nAs-of state (last fully observed day): {r['date']} = {_label(r['state'])}  "
          f"(Tmax={r['maxt']}F, Tmin={r['mint']}F, precip={r['pcpn']}\")")


def print_ml_forecast(art: dict, predictions: dict[int, np.ndarray],
                      target_dates: dict[int, str]) -> None:
    print("\n" + "=" * 88)
    print(f"ML CALIBRATED FORECAST  (trained 1948-{art['trained_through']}, "
          f"calibrated {art['calibration_window'][0]}-{art['calibration_window'][1]}, "
          f"neighbors {art.get('neighbor_stations', [])})")
    print("=" * 88)
    for h in art["horizons"]:
        td = target_dates[h]
        weekday = datetime.strptime(td, "%Y-%m-%d").strftime("%A")
        p = predictions[h]
        order = np.argsort(p)[::-1]
        top1, top2, top3 = order[:3]
        print(f"\n  {td} ({weekday}, h={h}):")
        print(f"    Top-1: {STATE_LABELS[top1]:12s} p={p[top1]:.3f}")
        print(f"    Top-2: {STATE_LABELS[top2]:12s} p={p[top2]:.3f}")
        print(f"    Top-3: {STATE_LABELS[top3]:12s} p={p[top3]:.3f}")
        wet_p = p[1] + p[2] + p[4] + p[5] + p[7] + p[8]
        warm_p = p[6] + p[7] + p[8]
        cold_p = p[0] + p[1] + p[2]
        print(f"    Aggregates: P(any precip)={wet_p:.3f}  "
              f"P(warm)={warm_p:.3f}  P(cold)={cold_p:.3f}")


def print_nws_forecast(nws_fetch: str | None, nws_by_date: dict[str, dict],
                       terciles: dict) -> None:
    print("\n" + "=" * 88)
    print(f"NWS 6-DAY FORECAST  (forecast_snapshots fetch {nws_fetch})")
    print("=" * 88)
    today = date.today()
    print(f"\n  {'Date':12s} {'Day':10s} {'Hi':>4s}  {'Lo':>4s}  {'PoP':>4s}  "
          f"{'9-state':12s}  Forecast text")
    print("  " + "-" * 84)
    for offset in range(0, 7):
        d = (today + timedelta(days=offset)).isoformat()
        weekday = (today + timedelta(days=offset)).strftime("%A")[:9]
        nws_day = nws_by_date.get(d)
        if not nws_day:
            print(f"  {d:12s} {weekday:10s}  (not in current 7-day forecast)")
            continue
        state, tmax, tmin, pop = classify_nws_day(nws_day, terciles, d)
        short = nws_day["shorts"][0] if nws_day["shorts"] else ""
        tmax_s = f"{tmax}F" if tmax is not None else " ?  "
        tmin_s = f"{tmin}F" if tmin is not None else " ?  "
        pop_s = f"{pop}%" if pop is not None else " ?  "
        print(f"  {d:12s} {weekday:10s} {tmax_s:>5s} {tmin_s:>5s} "
              f"{pop_s:>5s}  {_label(state):12s}  {short[:38]}")


def print_comparison(art: dict, predictions: dict[int, np.ndarray],
                     target_dates: dict[int, str],
                     nws_by_date: dict[str, dict], terciles: dict) -> None:
    print("\n" + "=" * 88)
    print("ML vs NWS (where target dates overlap)")
    print("=" * 88)
    print(f"\n  {'Target':12s} {'h':>2s}  {'ML top-1 (p)':<22s} "
          f"{'ML p(NWS pick)':<16s}  {'NWS regime':12s}  Match?")
    print("  " + "-" * 84)
    for h in art["horizons"]:
        td = target_dates[h]
        p = predictions[h]
        ml_top = int(np.argmax(p))
        nws_state, _, _, _ = classify_nws_day(nws_by_date.get(td), terciles, td)
        ml_top_str = f"{STATE_LABELS[ml_top]} ({p[ml_top]:.2f})"
        ml_p_nws = f"{p[nws_state]:.3f}" if nws_state is not None else "n/a"
        if nws_state is None:
            match = "n/a"
        elif ml_top == nws_state:
            match = "[Y] same top-1"
        else:
            match = "[N] disagree"
        print(f"  {td:12s} {h:>2d}  {ml_top_str:<22s} {ml_p_nws:<16s}  "
              f"{_label(nws_state):12s}  {match}")


def main() -> None:
    setup_utf8_stdout()
    art = load_artifact(MODEL_PATH)
    rows, neighbor_lookups = load_kcos_and_neighbors(art)

    t_idx = find_anchor_index(rows)
    if t_idx is None:
        print("No suitable as-of date found in cache.")
        return
    print_anchor(rows, t_idx)

    X = build_feature_row(rows, t_idx, art["doy_clim_temp"], neighbor_lookups)
    predictions = predict_horizons(art, X)

    t_d = datetime.strptime(rows[t_idx]["date"], "%Y-%m-%d").date()
    target_dates = {h: (t_d + timedelta(days=h)).isoformat()
                    for h in art["horizons"]}

    con = sqlite3.connect(DB)
    nws_fetch, nws_by_date = fetch_nws_today(con)

    print_ml_forecast(art, predictions, target_dates)
    print_nws_forecast(nws_fetch, nws_by_date, art["terciles"])
    print_comparison(art, predictions, target_dates, nws_by_date, art["terciles"])


if __name__ == "__main__":
    main()
