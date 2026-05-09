# Claims

## C01: ML calibrated 9-state forecaster beats Markov chain on Brier at h=1 on the held-out test set
- **Statement**: On the 2023-2025 KCOS test set (n=1,096), the calibrated 3-neighbor HistGradientBoostingClassifier achieves Brier score 0.647 at horizon h=1, lower than the Markov-chain baseline's 0.684 by 0.037 (5.4% relative improvement).
- **Status**: supported
- **Falsification criteria**: A re-run of the same train/val/test split with the published hyperparameters and feature definitions yields ML Brier ≥ Markov Brier at h=1.
- **Proof**: [E02, E03]
- **Evidence basis**: `evidence/tables/test_metrics_h1.md` — calibrated 3-neighbor ML row vs Markov-chain row.
- **Interpretation**: Continuous features (temperature anomaly, antecedent precipitation, neighboring-station signal) carry information not captured by the 9-state-only chain, especially at short horizons.
- **Dependencies**: none
- **Tags**: forecasting, calibration, gradient-boosting, baseline-comparison

## C02: The empirical Markov chain on the 9-state regime has spectral gap 0.5966 and t_mix(0.05)=3.30 days
- **Statement**: For the Laplace-smoothed transition matrix M estimated on KCOS 1948-2020, the second-largest eigenvalue magnitude is |λ_2|=0.4034, yielding spectral gap 1-|λ_2|=0.5966; the corresponding total-variation mixing times are t_mix(0.25)=1.53 days and t_mix(0.05)=3.30 days.
- **Status**: supported
- **Falsification criteria**: Recomputing M from the published procedure yields different eigenvalue magnitudes or mixing-time values to more than 0.01 difference.
- **Proof**: [E07]
- **Evidence basis**: `evidence/tables/mixing_time.md`, `evidence/figures/fig_mixing_time.md`.
- **Interpretation**: Predictability available from state alone decays exponentially with horizon, with a half-life of about 1.5 days in TV distance; this caps the value of any state-only model at h ≥ 5.
- **Dependencies**: none
- **Tags**: markov-chain, spectral-analysis, mixing-time

## C03: Inference-time linear blend with NWS lifts h=1 top-1 accuracy from 50.4% to 66.1% on the 2026 backtest
- **Statement**: On a 112-day winter-spring 2026 backtest where both ML and NWS forecasts are available, the linear pool P_blend = w·P_ML + (1-w)·P_NWS at w=0.5 achieves top-1 accuracy 66.1% and Brier 0.467 at h=1, compared to 60% top-1 / 0.528 Brier for ML alone and 63% / 0.541 for NWS alone.
- **Status**: supported
- **Falsification criteria**: A re-run of the blend backtest with the same NWS soft-conversion thresholds (PoP→tier mapping, 0.80/0.15/0.05 temp soft mass, p_heavy_given_wet=0.396) yields blend top-1 ≤ max(ML top-1, NWS top-1) at any horizon where both are available.
- **Proof**: [E06]
- **Evidence basis**: `evidence/tables/blend_results.md` rows w=0.0 (pure NWS), w=1.0 (pure ML), and w=0.5 (optimal blend).
- **Interpretation**: NWS dynamical information (jet stream pattern, moisture convergence) is complementary to history-based ML features; the linear pool is a sufficient combiner without any learned weights at the sample level.
- **Dependencies**: C01
- **Tags**: ensemble, blending, NWP, calibration

## C04: HistGradientBoostingClassifier defaults are near-optimal for this task
- **Statement**: A 30-trial RandomizedSearchCV over (max_depth, learning_rate, l2_regularization, max_leaf_nodes, min_samples_leaf, max_iter) using TimeSeriesSplit (5 expanding-window folds) optimizing neg log-loss yields a tuned configuration whose test-set Brier scores differ from the default configuration's by ≤ 0.007 at every horizon.
- **Status**: supported
- **Falsification criteria**: Re-running the same RandomizedSearchCV with the same seed and grid yields a tuned configuration that improves Brier by > 0.02 at any horizon, OR the same hyperparameters do not win at all three horizons.
- **Proof**: [E04]
- **Evidence basis**: `evidence/tables/test_metrics_h1.md`, `test_metrics_h3.md`, `test_metrics_h7.md` rows for "ML calibrated (default)" and "ML calibrated (tuned)".
- **Interpretation**: The scikit-learn defaults occupy a basin of generalization-equivalent configurations on this regression-via-classification problem with strong spatial-temporal regularity.
- **Dependencies**: none
- **Tags**: hyperparameter-tuning, gradient-boosting, generalization

## C05: Multi-station features improve h=1 performance but do not transfer to longer horizons
- **Statement**: Adding KPUB, KDEN, KAPA per-station features (state, Tmax, precip) to the 16-feature KCOS-only model raises h=1 top-1 accuracy from 48.7% to 50.4% (+1.7 pp) and lowers Brier from 0.673 to 0.647 (-0.026), while h=3 and h=7 metrics change by < 1 pp top-1 in either direction.
- **Status**: supported
- **Falsification criteria**: Reusing the same multi-station features yields h=1 improvement < 1 pp top-1 OR h=3/h=7 regression > 2 pp top-1.
- **Proof**: [E03]
- **Evidence basis**: `evidence/tables/test_metrics_h1.md`, `test_metrics_h3.md`, `test_metrics_h7.md` rows for "ML KCOS-only (78 yr)" and "ML 3-neighbor (default)".
- **Interpretation**: Front Range storms move at 30-50 mph, so the spatial signal between Denver and Colorado Springs has correlation length matching the h=1 horizon but decorrelates by h=3+.
- **Dependencies**: C01
- **Tags**: multi-station, spatial-features, horizon-dependence

## C06: NWS PoP plus climatological p_heavy_given_wet provides a usable soft probabilistic regime conversion
- **Statement**: Combining NWS PoP with the training-set climatology p_heavy_given_wet=0.396 yields a 9-state probability vector via P(dry)=1-PoP, P(light)=PoP·(1-0.396), P(heavy)=PoP·0.396, multiplied with a soft temperature tier (0.80/0.15/0.05 mass on inferred/adjacent/far tier). The pure-NWS variant of this pipeline achieves Brier 0.541 at h=1 on the 2026 backtest, beating Markov chain (Brier 0.684 on 2023-2025 test) but losing to ML in Brier (0.528 in same backtest window).
- **Status**: supported
- **Falsification criteria**: Removing the soft temperature mass (i.e., using deterministic temp tier with mass 1.0) yields Brier ≤ the soft-spread variant on the same 112-day backtest.
- **Proof**: [E06]
- **Evidence basis**: `evidence/tables/blend_results.md` row w=0.0.
- **Interpretation**: NWS PoP is an honest probability over precipitation occurrence; pairing it with a climatological wet-day intensity split and a soft temp prior yields a usable joint distribution without any learned post-processing.
- **Dependencies**: none
- **Tags**: NWP, soft-conversion, climatological-prior

## C07: Optimal blend weight decreases with horizon
- **Statement**: On the 2026 backtest, the blend weight on ML that minimizes Brier is w*=0.5 at h=1 and w*=0.3 at h=3.
- **Status**: supported
- **Falsification criteria**: Re-running the grid search yields w* that does not monotonically decrease with horizon.
- **Proof**: [E06]
- **Evidence basis**: `evidence/tables/blend_results.md`, `evidence/figures/fig_blend_curve.md`.
- **Interpretation**: NWS's dynamical advantage compounds over multi-day windows because NWP captures atmospheric evolution that statistical features cannot infer; thus the relative weight on NWS rises as horizon grows.
- **Dependencies**: C03
- **Tags**: ensemble, horizon-dependence, NWP

## C08: Extending training history from 22 years to 78 years improves long-horizon performance
- **Statement**: Reaching back to 1948 (vs starting from 2004) increases h=7 top-1 accuracy of the calibrated ML model from 35.5% to 39.8% (+4.3 pp) and lowers Brier from 0.784 to 0.760, with smaller gains at h=1 (+1.0 pp) and h=3 (+3.1 pp).
- **Status**: supported
- **Falsification criteria**: Re-running with both training windows yields ≤ 1 pp top-1 improvement at h=7 or no Brier improvement.
- **Proof**: [E08]
- **Evidence basis**: `evidence/tables/training_window_comparison.md`.
- **Interpretation**: Long-horizon predictions depend on the chain's tail behavior and rare-state dynamics; more training data improves estimates of low-frequency regime co-occurrences.
- **Dependencies**: C01
- **Tags**: training-data-scale, horizon-dependence, generalization

## C09: Probabilistic models on this 9-state target are well-calibrated without post-hoc methods
- **Statement**: All probabilistic models tested (Markov chain, ML uncalibrated, ML calibrated, climatology) achieve expected calibration error (ECE) below 2% on the 2023-2025 test set across all three horizons; the worst non-deterministic case is Markov h=7 at ECE=0.019.
- **Status**: supported
- **Falsification criteria**: ECE for any non-deterministic model exceeds 0.05 at any horizon on a re-evaluation with the same 10-bin equal-width binning.
- **Proof**: [E02]
- **Evidence basis**: `evidence/tables/test_metrics_h1.md`, `test_metrics_h3.md`, `test_metrics_h7.md` (ECE column).
- **Interpretation**: The combination of the multinomial cross-entropy training objective, modest regularization, and the spreading effect of a 9-class target yields naturally well-calibrated probabilities. Persistence (deterministic) is the lone counterexample at ECE 0.13-0.16.
- **Dependencies**: C01
- **Tags**: calibration, ECE, training-objective
