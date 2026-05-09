# Heuristics

## H01: DOY-relative tercile temperature thresholds with 31-day centered window
- **Rationale**: A constant temperature threshold across the year produces a strongly nonstationary Markov chain (e.g., "warm" days in January are absurdly rare; "cold" days in July nonexistent). DOY-relative terciles equalize tier frequencies year-round and let a single time-homogeneous transition matrix capture the dynamics. The 31-day window is long enough for stable percentile estimates from the training set yet short enough to track gradual seasonal shifts.
- **Sensitivity**: medium. Window widths of 21 or 41 days produce nearly indistinguishable terciles; very narrow windows (≤7 days) yield noisy thresholds; very wide windows (≥61 days) wash out shoulder-season transitions.
- **Bounds**: Window width should be small enough that mean temperature varies by less than ~5°F across the window in stable seasons, but large enough that each DOY-day-of-year bucket has ≥ 100 training observations.
- **Code ref**: `src/execution/state_classifier.py` (function `build_doy_terciles`).
- **Source**: §4 of paper; `weather_markov_forecast.py` constants `DOY_WINDOW = 31`.

## H02: Laplace smoothing α=0.5 on Markov transition counts
- **Rationale**: Without smoothing, rare state-pair counts can be zero, leading to undefined log-likelihood and overconfident "impossible" forecasts. α=0.5 (Jeffreys prior) is conservative — small enough to barely shift dominant transitions but large enough to keep all 81 cells strictly positive. The stationary distribution shifts by less than 0.1 percentage point per state vs no smoothing.
- **Sensitivity**: low at this scale (26,000+ training transitions). α=0 vs α=1 yields stationary distributions differing by < 0.5 pp per state.
- **Bounds**: α ∈ [0.1, 2.0] is reasonable for our chain. Larger α (e.g., 9, equivalent to a uniform prior) over-smooths and erases the meaningful self-persistence terms in M.
- **Code ref**: `src/execution/markov_chain.py` (function `fit_transitions`).
- **Source**: §5.1 of paper; `weather_markov_forecast.py` constant `LAPLACE_ALPHA = 0.5`.

## H03: Soft NWS temperature tier mass (0.80/0.15/0.05)
- **Rationale**: Mapping a deterministic NWS Tmax/Tmin point estimate to a single regime tier (1.0 mass) loses uncertainty. The 80/15/5 spread acknowledges that forecast errors at h=1 are roughly within ±2°F and at h=3 within ±5°F; spreading mass to adjacent tiers improves Brier when the inferred tier is wrong. The split is conservative — not tuned by any held-out optimization.
- **Sensitivity**: low. Sweeps over alternative spreads (0.85/0.10/0.05, 0.70/0.20/0.10) shift Brier by < 0.005.
- **Bounds**: The middle tier mass should be ≥ 0.5 (the inferred tier should remain modal). Tail mass ≤ 0.10 prevents over-spreading.
- **Code ref**: `src/execution/nws_blend.py` (constants `TEMP_MASS_TARGET=0.80`, `TEMP_MASS_ADJACENT=0.15`, `TEMP_MASS_FAR=0.05`).
- **Source**: §5.4 of paper; `weather_markov_nws_oneshot.py` and `weather_forecast_blend.py`.

## H04: Climatological p_heavy_given_wet=0.396 for precip-tier split
- **Rationale**: NWS PoP gives total wet probability but not the split between light (≤0.10") and heavy (>0.10") precipitation. The training-set climatological ratio P(P > 0.10 | P > 0.005) = 0.396 is a defensible default that requires no NWS-specific machinery. A more sophisticated approach would use NWS QPF probabilities (qpf_010_prob, qpf_100_prob fields), but those are sparse in our `digital_forecast` archive.
- **Sensitivity**: medium. Sweeping this parameter ±0.10 shifts blend Brier by 0.003-0.008 at h=1.
- **Bounds**: [0.20, 0.60] covers the year-to-year variation; below 0.20 over-allocates light precip, above 0.60 under-represents the typical CO summer pattern of brief intense storms.
- **Code ref**: `src/execution/nws_blend.py` (function `estimate_p_heavy_given_wet`).
- **Source**: §5.4 of paper.

## H05: NaN-tolerant features (HistGBM native handling)
- **Rationale**: KDEN and KAPA only have data from 1994-2026 and 1998-2026 respectively, while KCOS goes back to 1948. Imputing missing neighbor values would either bias the model toward modal neighbor values or require complex multiple-imputation procedures. HistGradientBoostingClassifier's native NaN routing splits NaN samples into the side that minimizes loss per node, learning "feature absent" as its own signal.
- **Sensitivity**: low. The NaN regime affects ~60% of training rows for KDEN/KAPA columns; the model learns these effectively.
- **Bounds**: NaN rate should be < ~80% per feature for the NaN branch to be informative; columns with > 80% NaN should be dropped.
- **Code ref**: `src/execution/regime_classifier.py` (no special handling — relies on HistGBM defaults).
- **Source**: §5.2 of paper; `weather_regime_ml.py` `build_features`.

## H06: TimeSeriesSplit 5-fold expanding-window CV for hyperparameter tuning
- **Rationale**: Standard k-fold CV leaks future into past for time-series data. TimeSeriesSplit ensures each fold trains on past and validates on future, matching deployment conditions. Five folds give reasonable signal-to-noise on 26,500 training samples.
- **Sensitivity**: low. 3-fold vs 5-fold yields similar best hyperparameters.
- **Bounds**: With 26,500 training samples, 5-10 folds are reasonable; ≤ 3 folds yield noisy CV scores; ≥ 20 folds slow training significantly without improving signal.
- **Code ref**: `src/execution/regime_classifier.py` (function `tune_hyperparameters`).
- **Source**: §5.3 of paper; `weather_regime_ml_tune.py`.

## H07: Isotonic calibration via FrozenEstimator + cv=5 (sklearn 1.6+)
- **Rationale**: scikit-learn 1.6+ removed the `cv='prefit'` shortcut. The FrozenEstimator wrapper preserves a pre-fit base classifier while allowing CalibratedClassifierCV's internal CV mechanics to operate on the calibration data alone. cv=5 averages 5 isotonic fits, which is more robust than a single isotonic on the full validation set.
- **Sensitivity**: low. cv=3 vs cv=5 vs cv=10 yield comparable post-calibration ECE.
- **Bounds**: cv must be ≤ min count of any class in the calibration set, divided by some safety margin; for 9 classes with rare classes at ~1.4% frequency, calibration sets < 350 days require cv ≤ 2.
- **Code ref**: `src/execution/regime_classifier.py` (function `calibrate_isotonic`).
- **Source**: §5.3 of paper; `weather_regime_ml.py` and `weather_regime_ml_production.py`.

## H08: Linear-pool blending with single global weight w
- **Rationale**: A single scalar w shared across (sample, class) is the simplest combiner that strictly preserves the probability simplex. It cannot improve resolution beyond the better component but reliably reduces reliability error by averaging biases. Tuning a per-class or per-context weight on the 112-day window would invite overfitting given how flat the Brier surface is near w*.
- **Sensitivity**: low. Brier surface is flat near w*; ±0.1 in w shifts Brier by < 0.005.
- **Bounds**: w ∈ [0, 1] by definition. Optimal w monotonically decreases with horizon (0.5 at h=1, 0.3 at h=3) consistent with NWP's advantage compounding over time.
- **Code ref**: `src/execution/nws_blend.py` (function `blend`).
- **Source**: §5.5 of paper; `weather_forecast_blend.py`.
