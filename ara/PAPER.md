---
title: "Calibrated Probabilistic Forecasting of Daily Weather Regimes via Gradient Boosting and Inference-Time NWS Blending"
authors: ["J. Manchester"]
year: 2026
venue: "Independent research note (KCOS pilot)"
doi: "n/a"
ara_version: "1.0"
domain: "weather forecasting / applied machine learning"
keywords:
  - Markov chain
  - gradient boosting
  - probability calibration
  - isotonic regression
  - NWP postprocessing
  - linear pool
  - mixing time
  - regime forecasting
  - HistGradientBoostingClassifier
  - inference-time blending
claims_summary:
  - "ML calibrated 9-state regime forecaster beats Markov on Brier at h=1, 3, 7 days on a 1,096-day held-out test set."
  - "Empirical KCOS regime chain has spectral gap 0.5966 and t_mix(0.05)=3.30 days, bounding Markov predictability."
  - "Inference-time linear-pool blend with NWS lifts h=1 top-1 accuracy from 50.4% (ML alone) to 66.1% on a 112-day backtest."
abstract: "We develop a calibrated probabilistic forecaster for daily weather regimes at Colorado Springs (KCOS) at 1-, 3-, and 7-day horizons. Each day is classified into one of nine regimes (three temperature tiers x three precipitation tiers), with temperature tiers being day-of-year-relative terciles to remove seasonal nonstationarity. We compare four models: (i) a first-order Markov chain, (ii) a gradient-boosted ensemble of HistGradientBoosting classifiers with 25 features drawn from KCOS history and three neighboring ACIS stations, isotonic-calibrated on a held-out year; (iii) a soft probabilistic interpretation of the operational NWS forecast; and (iv) an inference-time linear blend of the ML model and the NWS forecast. On a 2023-2025 held-out test set (n=1,096), the calibrated multi-station ML model attains 50.4% top-1 accuracy and Brier score 0.647 at h=1, a 12-point improvement over climatology. A spectral analysis of the Markov chain shows that the regime is effectively memoryless beyond approximately three days (t_mix(0.05)=3.30). At h=1, the inference-time blend with NWS reaches 66.1% top-1 (Brier 0.467) on a 112-day winter-spring 2026 backtest -- a 16-point gain over the ML model alone, demonstrating that history-based and dynamical forecasts capture complementary signal."
---

# Calibrated Probabilistic Forecasting of Daily Weather Regimes

## Overview

This paper develops a probabilistic regime forecaster for daily weather at Colorado Springs (KCOS), classifying each day into one of nine states (3 day-of-year-relative temperature tiers x 3 precipitation tiers) and predicting that state at horizons h ∈ {1, 3, 7}. We progressively enrich the model from a first-order Markov chain (`weather_markov_forecast.py`) to a calibrated gradient-boosted ensemble with multi-station features (`weather_regime_ml.py`), and finally to a linear-pool blend with the operational NWS forecast (`weather_forecast_blend.py`). Spectral analysis of the Markov chain quantifies the predictability ceiling for state-only models. The blend with NWS captures complementary signal: NWS provides dynamical information (jet stream pattern, moisture convergence) that history-based ML cannot infer; ML provides calibrated probabilities and spatial inertia that NWS's deterministic point forecasts lose.

## Layer Index

### Cognitive Layer (`/logic`)
| File | Description |
|------|-------------|
| [problem.md](logic/problem.md) | Observations -> gaps -> key insight on regime forecastability |
| [claims.md](logic/claims.md) | 9 falsifiable claims (C01-C09) |
| [concepts.md](logic/concepts.md) | 10 formal definitions (state, transition matrix, mixing time, Brier, ECE, isotonic, GBM, linear pool, etc.) |
| [experiments.md](logic/experiments.md) | 8 declarative verification plans (E01-E08) |
| [solution/architecture.md](logic/solution/architecture.md) | Component graph: data -> classifier -> features -> GBM -> calibrator -> blender |
| [solution/algorithm.md](logic/solution/algorithm.md) | Math + pseudocode for state classification, transition fit, GBM training, NWS soft conversion, blend |
| [solution/constraints.md](logic/solution/constraints.md) | Single-station, discrete states, NWS history limited to 2026+ |
| [solution/heuristics.md](logic/solution/heuristics.md) | 8 heuristics (H01-H08) including DOY-relative terciles, Laplace smoothing, soft NWS conversion |
| [related_work.md](logic/related_work.md) | 18 typed RW entries spanning Markov chains, NWP postprocessing, GBM, and calibration |

### Physical Layer (`/src`)
| File | Description | Claims |
|------|-------------|--------|
| [configs/training.md](src/configs/training.md) | Tuned hyperparameters with rationale and sensitivity | C01, C04 |
| [configs/model.md](src/configs/model.md) | 9-state encoding, feature schema, neighbor stations | C01, C02 |
| [execution/state_classifier.py](src/execution/state_classifier.py) | DOY-relative tercile temp tier + precip tier joint encoding | C01 |
| [execution/markov_chain.py](src/execution/markov_chain.py) | Transition fit, stationary, mixing-time analysis | C02 |
| [execution/regime_classifier.py](src/execution/regime_classifier.py) | GBM training + isotonic calibration | C01, C04, C05 |
| [execution/nws_blend.py](src/execution/nws_blend.py) | NWS soft conversion + linear-pool blend | C03, C06, C07 |
| [environment.md](src/environment.md) | Python 3.13.7, scikit-learn 1.8.0, lightgbm 4.6.0, hardware, seeds |

### Exploration Graph (`/trace`)
| File | Description |
|------|-------------|
| [exploration_tree.yaml](trace/exploration_tree.yaml) | 14-node research DAG with 2 dead-end branches |

### Evidence (`/evidence`)
| File | Description |
|------|-------------|
| [README.md](evidence/README.md) | Index of 8 tables + 4 figures |
