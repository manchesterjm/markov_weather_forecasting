# Solution Architecture

The end-to-end pipeline (Figure `fig_pipeline.pdf`) consists of seven components organized in three stages: data ingestion + state classification, feature engineering + ML training, and inference-time blending.

## Component Graph

```
ACIS daily climate (KCOS, KPUB, KDEN, KAPA, 1948+)
                    │
                    ▼
         ┌──────────────────────┐
         │ A. State Classifier  │  per-station DOY-relative terciles + precip thresholds
         └──────────┬───────────┘
                    │
                    ▼
         ┌──────────────────────┐         ┌──────────────────────┐
         │ B. Feature Builder   │         │ C. Markov Estimator  │
         │    (25 features)     │         │    (transition + smooth)│
         └──────────┬───────────┘         └──────────┬───────────┘
                    │                                │
                    ▼                                │
         ┌──────────────────────┐                    │
         │ D. GBM Trainer       │                    │
         │ (per horizon h)      │                    │
         └──────────┬───────────┘                    │
                    │                                │
                    ▼                                │
         ┌──────────────────────┐                    │
         │ E. Isotonic Calib.   │                    │
         │ (val-set FrozenEst.) │                    │
         └──────────┬───────────┘                    │
                    │                                │
        ┌───────────┼────────────────────────────────┤
        │           │                                │
        ▼           ▼                                ▼
   ┌─────────┐ ┌─────────────────────┐         ┌──────────┐
   │ ML      │ │ F. NWS Soft Convert │ <─NWS── │ Markov   │
   │ probs   │ │ (PoP→regime)        │ snapshot│ probs    │
   └────┬────┘ └──────────┬──────────┘         └────┬─────┘
        │                 │                         │
        └────► ┌──────────────────────┐ ◄───────────┘
               │ G. Linear-Pool Blend │  P_blend = w·P_ML + (1-w)·P_NWS
               └──────────┬───────────┘
                          ▼
                  Calibrated 9-state output
```

## A. State Classifier (`state_classifier.py`)

- **Purpose**: Map daily (T_max, T_min, P) → 9-state regime.
- **Inputs**: Per-day daily climate record from ACIS; precomputed DOY tercile thresholds for the station.
- **Outputs**: Integer state s ∈ {0, ..., 8}.
- **Interactions**: Used by both Feature Builder (to label history) and Markov Estimator (to count transitions).
- **Key design choice**: DOY-relative terciles use a 31-day centered window of the station's own training history, removing seasonal nonstationarity and making the transition matrix time-homogeneous.

## B. Feature Builder

- **Purpose**: Produce a 25-feature row per (date, station) suitable for the GBM.
- **Inputs**: Classified rows for KCOS plus per-station classified rows for neighbors; pre-computed DOY climatology mean.
- **Outputs**: numpy array X of shape (n_days, 25); list of categorical feature indices [0, 1, 2, 15, 16, 19, 22].
- **Interactions**: Consumed by the GBM Trainer.
- **Key design choice**: Missing neighbor data is encoded as NaN, exploiting HistGradientBoostingClassifier's native NaN routing rather than imputing.

## C. Markov Estimator

- **Purpose**: Fit and analyze the Markov transition matrix M and DOY-conditioned climatology.
- **Inputs**: Classified KCOS rows over the training window.
- **Outputs**: M ∈ [0,1]^{9×9}, climatology lookup `clim` ∈ [0,1]^{366×9}, eigenvalue spectrum, mixing-time statistics.
- **Interactions**: Provides a baseline forecast (M^h applied to current state) and a stationary-distribution sanity check.
- **Key design choice**: Laplace smoothing α=0.5 prevents zero-cell pathologies while keeping minimal effect on the stationary distribution.

## D. GBM Trainer

- **Purpose**: Train one HistGradientBoostingClassifier per horizon h ∈ {1, 3, 7}.
- **Inputs**: Feature matrix X, target labels y_h (shifted by h), train mask, validation mask.
- **Outputs**: Three trained classifiers with internal early-stopping (15% holdout, n_iter_no_change=10).
- **Interactions**: Output is consumed by Isotonic Calibrator.
- **Key design choice**: Categorical features (KCOS state lags, month, neighbor-state) are flagged via the `categorical_features` parameter; learning_rate=0.0156, max_depth=3, max_leaf_nodes=15, l2_regularization=10.

## E. Isotonic Calibrator

- **Purpose**: Map raw GBM probabilities to calibrated probabilities via per-class isotonic regression.
- **Inputs**: Trained base GBM (frozen via FrozenEstimator), held-out calibration data (2021-2022 for evaluation; 2024-2026 for production).
- **Outputs**: A CalibratedClassifierCV wrapping the base classifier; predict_proba returns calibrated 9-class distributions.
- **Interactions**: Final ML probability source for downstream consumers (live forecaster, blend).
- **Key design choice**: Uses sklearn 1.6+ FrozenEstimator pattern with cv=5 internal calibration folds; this replaces the deprecated `cv='prefit'` shortcut.

## F. NWS Soft Conversion

- **Purpose**: Convert the deterministic NWS forecast (T_max, T_min, PoP, short text) into a 9-state probability vector.
- **Inputs**: Daily NWS forecast (day + night periods); current station's DOY tercile thresholds.
- **Outputs**: 9-state probability vector summing to 1.
- **Interactions**: One side of the linear pool.
- **Key design choice**: Soft temperature mass 0.80/0.15/0.05 around inferred tier; precipitation tier from PoP × climatological p_heavy_given_wet=0.396; joint = product.

## G. Linear-Pool Blend

- **Purpose**: Combine ML and NWS probabilities into a single calibrated forecast.
- **Inputs**: P_ML (from E), P_NWS (from F), scalar w ∈ [0, 1].
- **Outputs**: P_blend(c) = w·P_ML(c) + (1-w)·P_NWS(c).
- **Interactions**: Final forecasting output for live use.
- **Key design choice**: Single global w (no per-sample mixing) tuned in-sample on the 112-day backtest; w*=0.5 at h=1, w*=0.3 at h=3.
