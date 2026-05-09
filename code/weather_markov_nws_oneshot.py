"""Single-instance forecast comparison: Markov vs NWS-text vs NBM vs persistence
vs climatology vs actuals.

As-of date: 2026-05-01 (8 days ago). Targets: 5/2 (h=1), 5/4 (h=3), 5/8 (h=7).
All forecasts converted to the same 9-state regime used by weather_markov_forecast.

Run:
    cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_markov_nws_oneshot.py
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from weather_regime_pkg import (POP_DRY_MAX, POP_HEAVY_MIN, STATE_LABELS,
                                build_doy_terciles, classify, doy, fetch_acis,
                                fit_climatology, fit_transitions, precip_tier,
                                setup_utf8_stdout, temp_tier)

DB = Path(__file__).parent / "weather_data" / "weather.db"

AS_OF_DATE = "2026-05-01"
AS_OF_FETCH = "2026-05-01T22:05:02Z"
TARGETS = [
    ("2026-05-02", 1, "Saturday"),
    ("2026-05-04", 3, "Monday"),
    ("2026-05-08", 7, "Friday"),
]

MM_TO_IN = 0.0393701


def _label(s: int | None) -> str:
    return STATE_LABELS[s] if s is not None else "-"


def _k_to_f(k: float) -> float:
    return (k - 273.15) * 9 / 5 + 32


def _pop_to_tier(max_pop: float | None) -> int | None:
    if max_pop is None:
        return None
    if max_pop < POP_DRY_MAX:
        return 0
    if max_pop < POP_HEAVY_MIN:
        return 1
    return 2


def fetch_nws_text(con: sqlite3.Connection) -> dict[str, dict]:
    cur = con.cursor()
    cur.execute(
        "SELECT period_name, is_daytime, forecast_time, temperature, "
        "precipitation_probability, short_forecast "
        "FROM forecast_snapshots WHERE fetch_time=? ORDER BY forecast_time",
        (AS_OF_FETCH,),
    )
    by_date: dict[str, dict] = {}
    for period, is_day, ft_str, temp, pop, short in cur.fetchall():
        ft = datetime.fromisoformat(ft_str)
        local_date = ft.date().isoformat()
        d = by_date.setdefault(local_date, {"highs": [], "lows": [], "pops": [],
                                            "shorts": [], "periods": []})
        if is_day and temp is not None:
            d["highs"].append(temp)
        elif not is_day and temp is not None:
            d["lows"].append(temp)
        if pop is not None:
            d["pops"].append(pop)
        d["shorts"].append(short)
        d["periods"].append(period)
    return by_date


def fetch_nbm(con: sqlite3.Connection) -> tuple[str | None, dict[str, dict]]:
    """Pool all NBM fetches issued on AS_OF_DATE; latest record per
    (valid_time, field) wins. See module docstring for the 12-hr period
    convention used to map valid_time -> local day."""
    cur = con.cursor()
    cur.execute(
        "SELECT fetch_time, valid_time, max_temp_k, min_temp_k, total_precip_mm "
        "FROM nbm_forecasts WHERE fetch_time LIKE ? ORDER BY fetch_time",
        (f"{AS_OF_DATE}%",),
    )
    rows = cur.fetchall()
    if not rows:
        return None, {}

    latest_max: dict[str, tuple[str, float]] = {}
    latest_min: dict[str, tuple[str, float]] = {}
    latest_ppt: dict[str, tuple[str, float]] = {}
    for ft, vt_str, max_k, min_k, ppt in rows:
        if max_k is not None:
            latest_max[vt_str] = (ft, max_k)
        if min_k is not None:
            latest_min[vt_str] = (ft, min_k)
        if ppt is not None:
            latest_ppt[vt_str] = (ft, ppt)

    by_date: dict[str, dict] = {}
    for vt_str, (_ft, val) in latest_max.items():
        vt = datetime.fromisoformat(vt_str)
        if vt.hour == 0:
            local_d = (vt.date() - timedelta(days=1)).isoformat()
            by_date.setdefault(local_d, {"max_k": None, "min_k": None,
                                         "ppt_mm": 0.0})["max_k"] = val
    for vt_str, (_ft, val) in latest_min.items():
        vt = datetime.fromisoformat(vt_str)
        if vt.hour == 12:
            local_d = vt.date().isoformat()
            by_date.setdefault(local_d, {"max_k": None, "min_k": None,
                                         "ppt_mm": 0.0})["min_k"] = val
    for vt_str, (_ft, val) in latest_ppt.items():
        vt = datetime.fromisoformat(vt_str)
        local_d = (vt - timedelta(hours=12)).date().isoformat()
        d = by_date.setdefault(local_d, {"max_k": None, "min_k": None, "ppt_mm": 0.0})
        d["ppt_mm"] = (d["ppt_mm"] or 0.0) + val

    return max(r[0] for r in rows), by_date


def fit_baselines(rows: list[dict]) -> tuple[list[dict], dict, np.ndarray, np.ndarray, int]:
    """Train Markov + climatology on data <= AS_OF_DATE."""
    train = [r for r in rows if r["date"] <= AS_OF_DATE]
    print(f"Training set: {train[0]['date']} -> {train[-1]['date']} "
          f"({len(train)} days)")
    terciles = build_doy_terciles(train)
    classify(train, terciles)
    M, pairs = fit_transitions(train)
    clim = fit_climatology(train)
    print(f"Markov fit on {pairs} contiguous transitions")
    return train, terciles, M, clim, pairs


def collect_actuals(rows: list[dict], terciles: dict) -> dict[str, dict]:
    target_dates = {t[0] for t in TARGETS}
    actuals = {r["date"]: r for r in rows if r["date"] in target_dates}
    classify(list(actuals.values()), terciles)
    return actuals


def _print_actual(act: dict | None, act_s: int | None) -> None:
    if act:
        print(f"  ACTUAL:      {_label(act_s):14s}  "
              f"(Tmax={act['maxt']}F, Tmin={act['mint']}F, precip={act['pcpn']}\")")
    else:
        print("  ACTUAL:      no data")


def _eval_markov(M_pow_h: np.ndarray, s0: int, act_s: int | None
                 ) -> tuple[int, float, np.ndarray]:
    probs = M_pow_h[s0]
    top = int(np.argmax(probs))
    pact = float(probs[act_s]) if act_s is not None else float("nan")
    print(f"  MARKOV:      {_label(top):14s}  "
          f"(top-1 p={probs[top]:.3f}; p(actual)={pact:.3f})")
    print("               top-3: " + ", ".join(
        f"{STATE_LABELS[i]} ({probs[i]:.2f})"
        for i in np.argsort(probs)[::-1][:3]))
    return top, pact, probs


def _eval_nws_text(nws_d: dict | None, terciles: dict, tdate: str
                   ) -> int | None:
    if not (nws_d and nws_d["highs"] and nws_d["lows"] and nws_d["pops"]):
        print("  NWS-text:    not in 7-day forecast")
        return None
    tmax = max(nws_d["highs"])
    tmin = min(nws_d["lows"])
    avg_t = 0.5 * (tmax + tmin)
    tt = temp_tier(avg_t, terciles[doy(tdate)])
    max_pop = max(nws_d["pops"])
    pt = _pop_to_tier(max_pop)
    state = (tt * 3 + pt) if (tt is not None and pt is not None) else None
    short = nws_d["shorts"][0] if nws_d["shorts"] else ""
    print(f"  NWS-text:    {_label(state):14s}  "
          f"(Hi={tmax}F, Lo={tmin}F, max PoP={max_pop}%, \"{short[:42]}\")")
    return state


def _eval_nbm(nbm_d: dict | None, terciles: dict, tdate: str) -> int | None:
    if not (nbm_d and nbm_d["max_k"] is not None and nbm_d["min_k"] is not None):
        print("  NBM:         insufficient data")
        return None
    tmax_f = _k_to_f(nbm_d["max_k"])
    tmin_f = _k_to_f(nbm_d["min_k"])
    ppt_in = (nbm_d["ppt_mm"] or 0.0) * MM_TO_IN
    avg_t = 0.5 * (tmax_f + tmin_f)
    tt = temp_tier(avg_t, terciles[doy(tdate)])
    pt = precip_tier(ppt_in)
    state = (tt * 3 + pt) if (tt is not None and pt is not None) else None
    print(f"  NBM:         {_label(state):14s}  "
          f"(Hi={tmax_f:.0f}F, Lo={tmin_f:.0f}F, precip={ppt_in:.2f}in)")
    return state


def _eval_climatology(clim: np.ndarray, tdate: str, act_s: int | None
                      ) -> tuple[int, float]:
    probs = clim[doy(tdate) - 1]
    top = int(np.argmax(probs))
    pact = float(probs[act_s]) if act_s is not None else float("nan")
    print(f"  CLIMATOLOGY: {_label(top):14s}  "
          f"(top-1 p={probs[top]:.3f}; p(actual)={pact:.3f})")
    return top, pact


def evaluate_targets(s0: int, M_pow: dict[int, np.ndarray], clim: np.ndarray,
                     terciles: dict, actuals: dict[str, dict],
                     nws_text: dict, nbm: dict) -> list[dict]:
    scorecard: list[dict] = []
    for tdate, h, wd in TARGETS:
        print(f"\n--- {tdate} ({wd}, h={h}) ---")
        act = actuals.get(tdate)
        act_s = act["state"] if act and act["state"] is not None else None
        _print_actual(act, act_s)

        m_top, m_pact, _ = _eval_markov(M_pow[h], s0, act_s)
        nws_s = _eval_nws_text(nws_text.get(tdate), terciles, tdate)
        nbm_s = _eval_nbm(nbm.get(tdate), terciles, tdate)
        print(f"  PERSISTENCE: {_label(s0):14s}  (= state on {AS_OF_DATE})")
        c_top, c_pact = _eval_climatology(clim, tdate, act_s)

        scorecard.append({
            "date": tdate, "h": h, "actual": act_s,
            "markov_top": m_top, "markov_p_actual": m_pact,
            "nws_text": nws_s, "nbm": nbm_s, "persist": s0,
            "clim_top": c_top, "clim_p_actual": c_pact,
        })
    return scorecard


def print_scorecard(scorecard: list[dict]) -> None:
    print("\n" + "=" * 100)
    print("Scorecard")
    print("=" * 100)
    print(f"{'Target':<12s} {'Actual':<14s} {'Markov':<15s} {'NWS-text':<15s} "
          f"{'NBM':<15s} {'Persist':<15s} {'Clim':<15s}")
    print("-" * 100)

    def mark(state: int | None, actual: int | None) -> str:
        if state is None:
            return "n/a".ljust(15)
        tag = " [Y]" if state == actual else " [N]"
        return f"{_label(state)}{tag}".ljust(15)

    for sc in scorecard:
        print(f"{sc['date']:<12s} "
              f"{_label(sc['actual']):<14s} "
              f"{mark(sc['markov_top'], sc['actual'])} "
              f"{mark(sc['nws_text'], sc['actual'])} "
              f"{mark(sc['nbm'], sc['actual'])} "
              f"{mark(sc['persist'], sc['actual'])} "
              f"{mark(sc['clim_top'], sc['actual'])}")


def print_probabilistic_summary(scorecard: list[dict]) -> None:
    print("\nProbability assigned to actual state:")
    print(f"{'Target':<12s} {'Markov p(actual)':<20s} "
          f"{'Clim p(actual)':<20s} {'Markov advantage':<20s}")
    for sc in scorecard:
        if sc["actual"] is None:
            continue
        adv = sc["markov_p_actual"] - sc["clim_p_actual"]
        print(f"{sc['date']:<12s} {sc['markov_p_actual']:<20.3f} "
              f"{sc['clim_p_actual']:<20.3f} {adv:<+20.3f}")


def main() -> None:
    setup_utf8_stdout()
    rows = fetch_acis()
    train, terciles, M, clim, _ = fit_baselines(rows)

    current = next(r for r in train if r["date"] == AS_OF_DATE)
    s0 = current["state"]
    print(f"\nState on {AS_OF_DATE}: {_label(s0)} "
          f"(Tmax={current['maxt']}F, Tmin={current['mint']}F, "
          f"precip={current['pcpn']}\")")

    con = sqlite3.connect(DB)
    nws_text = fetch_nws_text(con)
    nbm_fetch, nbm = fetch_nbm(con)
    print(f"NWS-text snapshot: {AS_OF_FETCH}  ({len(nws_text)} days)")
    print(f"NBM snapshot:      {nbm_fetch}  ({len(nbm)} days)")

    actuals = collect_actuals(rows, terciles)
    M_pow = {h: np.linalg.matrix_power(M, h) for h in [1, 3, 7]}

    print("\n" + "=" * 100)
    print(f"Forecasts as-of {AS_OF_FETCH}  |  current state: {_label(s0)}")
    print("=" * 100)
    scorecard = evaluate_targets(s0, M_pow, clim, terciles, actuals, nws_text, nbm)
    print_scorecard(scorecard)
    print_probabilistic_summary(scorecard)


if __name__ == "__main__":
    main()
