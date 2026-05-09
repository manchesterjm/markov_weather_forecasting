# KCOS Regime Forecasting

Personal research project: a 9-state daily weather regime model for Colorado Springs (KCOS). State encoding is `s = 3 * temp_tier + precip_tier` over DOY-relative temperature terciles and fixed precipitation thresholds. The pipeline trains a per-horizon HistGradientBoostingClassifier, isotonically calibrates on a held-out validation window, and at inference time linearly blends the calibrated ML probabilities with a soft probabilistic interpretation of the live NWS forecast.

For the full study (state design, baseline justification, calibration analysis, blend ablation), see `paper.pdf`. For machine-readable structure (claims, evidence, code stubs, exploration graph), see `ara/PAPER.md`.

## Quickstart

Live forecast (uses the production calibrated artifact, falls back to the test-evaluated one):

```bash
cd /mnt/d/Scripts
/mnt/d/Python313/python.exe weather_forecast_now.py
```

Retrain (test-evaluated; preserves the 2023-2025 holdout):

```bash
/mnt/d/Python313/python.exe weather_regime_ml.py            # baseline HistGBM
/mnt/d/Python313/python.exe weather_regime_ml_tune.py       # RandomizedSearch over HistGBM
/mnt/d/Python313/python.exe weather_regime_ml_lgbm.py       # LightGBM variant
```

Retrain (production; no held-out test, uses the tuned hyperparameters and the most recent ~2 yrs as calibration window):

```bash
/mnt/d/Python313/python.exe weather_regime_ml_production.py
```

NWS-blend backtest:

```bash
/mnt/d/Python313/python.exe weather_forecast_blend.py
```

Markov diagnostic and Markov-vs-NWS one-shot comparison:

```bash
/mnt/d/Python313/python.exe weather_markov_forecast.py
/mnt/d/Python313/python.exe weather_markov_nws_oneshot.py
```

## Artifacts

Pickles live in `D:\Scripts\weather_data\`.

| File                              | Trained through | Calibration window      | Held-out test? | Purpose                           |
|-----------------------------------|-----------------|-------------------------|----------------|-----------------------------------|
| `regime_classifiers.pkl`          | 2020-12-31      | 2021-01-01 .. 2022-12-31 | yes (2023-25)  | reference; backs paper metrics    |
| `regime_classifiers_lgbm.pkl`     | 2020-12-31      | 2021-01-01 .. 2022-12-31 | yes (2023-25)  | LightGBM variant for comparison   |
| `regime_classifiers_production.pkl` | 2023-12-31    | 2024-01-01 .. 2026-04-30 | no             | live forecasts (preferred)        |

All artifacts share the same dict schema: `{models, feature_indices, feature_names, horizons, trained_through, calibration_window, test_window, doy_clim_temp, terciles, neighbor_stations, neighbor_terciles, ...}`. `weather_forecast_now.py` auto-prefers the production artifact and falls back to the test-evaluated one.

ACIS daily caches (KCOS + KPUB + KDEN + KAPA) are JSON files in the same directory.

## Code layout

A snapshot of the package and trainer scripts is committed under `code/` for paper reproducibility:

```
code/
├── generate_figures.py             # figure-generation script for paper
├── weather_regime_pkg/             # shared package (state classifier, Markov, features,
│   ├── __init__.py                 #   metrics, NWS blend, RegimeForecastTrainer)
│   ├── _io.py
│   ├── acis.py
│   ├── state_classifier.py
│   ├── markov.py
│   ├── features.py
│   ├── metrics.py
│   ├── nws.py
│   └── trainer.py
├── weather_markov_forecast.py      # Markov-baseline diagnostic
├── weather_regime_ml.py            # train + calibrate (test-evaluated)
├── weather_regime_ml_tune.py       # RandomizedSearch over HistGBM
├── weather_regime_ml_lgbm.py       # LightGBM variant
├── weather_regime_ml_production.py # production retrain (no test split)
├── weather_forecast_now.py         # live forecast vs NWS
├── weather_forecast_blend.py       # NWS-blend backtest, optimal w
└── weather_markov_nws_oneshot.py   # single-instance multi-source comparison
```

The four trainer scripts are thin shims over `RegimeForecastTrainer(TrainerConfig(...)).run()`; see `code/weather_regime_pkg/trainer.py` for the orchestrator.

**Canonical install location** (Josh's machine): `D:\Scripts\` (package + scripts are run from there alongside `weather_data\weather.db`). The `code/` snapshot in this repo is for paper reproducibility — to actually run the scripts you'll need to either:
1. Place them at `D:\Scripts\` alongside the supporting `weather_data\` directory (KCOS ACIS cache, classifier pickles, the main weather.db), or
2. Edit the `Path(__file__).parent / "weather_data"` path constants in the runner scripts to point to wherever you keep the artifacts.

The `weather_regime_pkg` is also imported as a library by the production project at https://github.com/manchesterjm/colorado_springs_weather_ml.

## Pipeline

See `figures/fig_pipeline.pdf`. The ARA at `ara/` contains the complete claim/evidence graph and per-experiment trace.
