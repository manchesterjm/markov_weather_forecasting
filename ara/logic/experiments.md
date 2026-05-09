# Experiments

## E01: Markov-baseline backtest at h=1, 3, 7
- **Verifies**: C02
- **Setup**:
  - Model: First-order Markov chain on 9-state regime, fit by smoothed (α=0.5) maximum likelihood.
  - Hardware: Single-machine CPU (no GPU required).
  - Dataset: ACIS daily KCOS T_max, T_min, P from 1948-04-01 to 2025-12-31 (~28,500 classifiable days).
  - System: Python 3.13.7 with numpy and scikit-learn 1.8.0.
- **Procedure**:
  1. Fetch ACIS daily T_max, T_min, P for KCOS over the full window.
  2. Build DOY-relative tercile thresholds for temperature on the training window 1948-2020 using a 31-day centered window.
  3. Classify every day into one of 9 states using the (temp tier, precip tier) joint encoding.
  4. Estimate transition matrix M on contiguous day-pairs in the training window with Laplace smoothing α=0.5.
  5. For each test day t in 2023-2025 and each horizon h ∈ {1, 3, 7}, compute argmax_j M^h_{s_t, j} and the full row distribution.
  6. Compute top-1 accuracy, multi-class Brier score, log-loss, and 10-bin ECE against actual states.
  7. Compare against persistence (deterministic = current state) and climatology (DOY-conditional base rates) baselines.
- **Metrics**: Top-1 accuracy (%), multi-class Brier score, log-loss (nats), expected calibration error (ECE).
- **Expected outcome**:
  - Markov chain beats both persistence and climatology on Brier at h=1.
  - Markov chain top-1 accuracy degrades toward climatology levels by h=7 (consistent with mixing-time analysis).
  - Persistence has poor calibration (high ECE) due to its deterministic nature.
- **Baselines**: Persistence, climatology.
- **Dependencies**: none

## E02: ML calibrated forecaster vs Markov on test set
- **Verifies**: C01, C09
- **Setup**:
  - Model: HistGradientBoostingClassifier per horizon, isotonic-calibrated via FrozenEstimator + CalibratedClassifierCV(cv=5).
  - Hardware: Single-machine CPU.
  - Dataset: Same ACIS KCOS data as E01, plus per-station classifications for KPUB (1954+), KDEN (1994+), KAPA (1998+).
  - System: scikit-learn 1.8.0 with categorical_features set to [0, 1, 2, 15, 16, 19, 22].
- **Procedure**:
  1. Extend ACIS data ingest to KPUB, KDEN, KAPA; classify each station with its own DOY-relative terciles.
  2. Build a 25-feature matrix per training day: (16 KCOS features) + (3 features × 3 neighbors).
  3. Train one HistGradientBoostingClassifier per horizon with default-then-tuned hyperparameters on the training window.
  4. Calibrate each base classifier on the validation window (2021-2022).
  5. Evaluate on the 2023-2025 test set.
  6. Compute ECE before and after calibration; compare to baselines from E01.
- **Metrics**: Top-1 accuracy, Brier score, log-loss, ECE.
- **Expected outcome**:
  - ML calibrated improves Brier over Markov chain at h=1 by a meaningful margin.
  - ECE remains < 2% for both calibrated and uncalibrated ML, confirming the base GBM is naturally well-calibrated.
  - Improvements at h=3 and h=7 are smaller, consistent with mixing-time-induced predictability decay.
- **Baselines**: Markov chain (E01), persistence, climatology.
- **Dependencies**: E01

## E03: Multi-station ablation
- **Verifies**: C05
- **Setup**:
  - Models: Three variants — (a) KCOS-only 16-feature, (b) KPUB-only 19-feature, (c) 3-neighbor 25-feature.
  - Hardware: Same as E02.
  - Dataset: Same as E02.
- **Procedure**:
  1. Train each variant with identical hyperparameters and the same train/val/test splits.
  2. Compare top-1 accuracy and Brier across all three at h=1, 3, 7.
- **Metrics**: Top-1 accuracy, Brier score per horizon.
- **Expected outcome**:
  - The 3-neighbor variant shows the largest gain at h=1 over KCOS-only.
  - h=3 and h=7 metrics are within noise across variants.
  - KPUB-only does not recover the 3-neighbor h=1 gain (i.e., KDEN/KAPA contribute genuinely useful information at h=1).
- **Baselines**: KCOS-only.
- **Dependencies**: E02

## E04: Hyperparameter sweep (RandomizedSearchCV + TimeSeriesSplit)
- **Verifies**: C04
- **Setup**:
  - Model: HistGradientBoostingClassifier with 6-dimensional hyperparameter grid.
  - Hardware: Single-machine CPU, n_jobs=-1 for parallel CV.
  - Search space: max_depth ∈ {3, 4, 5, 6, 7, 8, 10, None}, learning_rate log-uniform [0.01, 0.15], l2_regularization ∈ {0, 0.1, 0.5, 1, 2, 5, 10}, min_samples_leaf ∈ {10, 20, 30, 50, 100, 200}, max_leaf_nodes ∈ {15, 31, 63, 127, 255}, max_iter ∈ {200, 400, 600}.
- **Procedure**:
  1. For each horizon h ∈ {1, 3, 7}, configure a TimeSeriesSplit with 5 expanding-window folds.
  2. Run RandomizedSearchCV with 30 trials, scoring=neg_log_loss.
  3. Refit best estimator on full training data; calibrate on validation set.
  4. Compare test-set metrics against default-hyperparameter baseline from E02.
- **Metrics**: Top-1 accuracy, Brier score, log-loss; best CV neg-log-loss; best hyperparameters per horizon.
- **Expected outcome**:
  - The tuned configuration is more conservative (smaller depth, lower learning rate, higher l2) than scikit-learn defaults.
  - Test-set Brier difference between default and tuned is small at every horizon.
  - The same hyperparameters win at all three horizons (artifact of shared random seed).
- **Baselines**: Default-hyperparameter ML from E02.
- **Dependencies**: E02

## E05: LightGBM swap comparison
- **Verifies**: C04
- **Setup**:
  - Model: lightgbm.LGBMClassifier with parameters mapped from tuned HistGBM (num_leaves=15, max_depth=3, learning_rate=0.0156, reg_lambda=10, min_child_samples=10, n_estimators=600).
  - Hardware: Single-machine CPU.
- **Procedure**:
  1. Replace HistGradientBoostingClassifier with LGBMClassifier; pass categorical_feature indices.
  2. Train, calibrate (FrozenEstimator + isotonic), evaluate on test set.
  3. Compare to HistGBM tuned variant.
- **Metrics**: Top-1 accuracy, Brier score, log-loss, ECE; best_iteration per horizon.
- **Expected outcome**:
  - LightGBM achieves competitive or slightly better h=1 metrics, similar h=7 metrics, possibly worse h=3 (architectural differences in tree-construction priors).
  - No clear universal winner; horizon-specific choice may differ.
- **Baselines**: HistGBM tuned variant.
- **Dependencies**: E04

## E06: NWS soft conversion + linear-pool blend backtest
- **Verifies**: C03, C06, C07
- **Setup**:
  - Component models: ML calibrated 3-neighbor (from E02) and NWS soft conversion.
  - Backtest window: 2026-01-09 to 2026-05-01 (limited by joint availability of NWS forecast_snapshots and ACIS actuals); n=112 per horizon.
  - Hardware: Single-machine CPU.
- **Procedure**:
  1. For each as-of date d in the backtest window: load latest NWS forecast_snapshots issued on d; load corresponding ACIS data through d; classify; build ML feature row.
  2. Convert the NWS day-period and night-period forecasts for each target_date = d + h into a 9-state probability vector using P(dry)=1-PoP, P(light)=PoP·(1-0.396), P(heavy)=PoP·0.396, with soft temperature mass 0.80/0.15/0.05 around the inferred tile.
  3. For each w in {0, 0.1, ..., 1.0}, compute P_blend = w·P_ML + (1-w)·P_NWS; score against actual.
  4. Identify w* per horizon as argmin of mean Brier.
- **Metrics**: Top-1 accuracy, Brier score; w*.
- **Expected outcome**:
  - Pure NWS performs well at h=1 and h=3; NWS for h=7 is unavailable (forecast_snapshots reach only 6 days).
  - The linear pool's optimal w* is interior (not 0 or 1) at h=1 and h=3.
  - w* monotonically decreases with horizon.
- **Baselines**: Pure ML (w=1), pure NWS (w=0).
- **Dependencies**: E02

## E07: Markov chain spectral analysis
- **Verifies**: C02
- **Setup**:
  - Model: M from E01.
  - Hardware: Single-machine CPU.
- **Procedure**:
  1. Compute eigendecomposition of M and identify the eigenvalue closest to 1 (gives stationary distribution).
  2. Sort remaining eigenvalues by magnitude; report |λ_2|.
  3. Compute t_mix(0.25) = log(0.25)/log(|λ_2|) and t_mix(0.05) = log(0.05)/log(|λ_2|).
  4. Compute max_i ||M^h_{i,·} - π*||_TV for h = 1, 2, 3, 5, 7, 14, 30.
  5. Compare empirical TV-decay curve to spectral-gap prediction |λ_2|^h.
- **Metrics**: |λ_1|, |λ_2|, |λ_3|, ..., spectral gap, t_mix, TV distance per horizon.
- **Expected outcome**:
  - π* matches the empirical training distribution to within Monte Carlo error per state.
  - TV decay closely tracks |λ_2|^h (geometric).
  - By h=14 the chain has effectively mixed; by h=7 max TV is below 0.01.
- **Baselines**: none (analytical experiment).
- **Dependencies**: E01

## E08: Training-window ablation (22 yr vs 78 yr)
- **Verifies**: C08
- **Setup**:
  - Model: ML calibrated with same hyperparameters and feature set across both variants.
  - Variants: train_start = 2004-07-01 (22 yr) vs train_start = 1948-04-01 (78 yr); train_end held at 2020-12-31.
  - Hardware: Single-machine CPU.
- **Procedure**:
  1. Train two ML variants with identical procedures except start of training window.
  2. Calibrate on the same validation set (2021-2022) and evaluate on the same test set (2023-2025).
  3. Compare per-horizon top-1 and Brier.
- **Metrics**: Top-1 accuracy, Brier score, ECE.
- **Expected outcome**:
  - Longer training window improves all horizons.
  - Improvement is largest at h=7, where rare-state dynamics matter more and the chain has nearly mixed.
- **Baselines**: 22-yr variant.
- **Dependencies**: E02
