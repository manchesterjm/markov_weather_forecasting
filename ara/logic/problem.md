# Problem Specification

## Observations

### O1: Markov chains have a long applied history beyond Markov's original 1906 example
- **Statement**: Markov-chain machinery has underwritten consequential applications including Manhattan-Project Monte Carlo neutron transport (Metropolis & Ulam 1949) and Google PageRank (Page et al. 1999). Domain applications include daily-rainfall occurrence (Gabriel & Neumann 1962) and HMM precipitation models (Zucchini & Guttorp 1991).
- **Evidence**: Cited references RW01-RW06 in `logic/related_work.md`.
- **Implication**: A first-order Markov chain on a small discrete state space is a credible *baseline* for daily regime forecasting and serves as a yardstick for more powerful methods.

### O2: KCOS daily climate is markedly imbalanced toward dry-tier states
- **Statement**: Across 6,758 classifiable training days (1948-2020), 76.8% are in a dry tier (cold-dry 19.00%, norm-dry 27.76%, warm-dry 30.06%); 8.7% are in any heavy-precipitation tier; warm-heavy is the rarest single state at 1.35%.
- **Evidence**: `evidence/tables/state_climatology.md`, Figure `fig_state_distribution.pdf`.
- **Implication**: Both Brier score and top-1 accuracy ceilings are constrained by this imbalance. Models that simply predict the modal state already get ~30% top-1 by climatology.

### O3: The empirical Markov chain over the 9-state regime mixes quickly
- **Statement**: |λ_2(M)| = 0.4034 yields a spectral gap of 0.5966; t_mix(0.25)=1.53 days, t_mix(0.05)=3.30 days. Maximum row-to-stationary TV distance falls to 0.008 by h=7 and ~0 by h=14.
- **Evidence**: `evidence/tables/mixing_time.md`, `evidence/figures/fig_mixing_time.md`.
- **Implication**: Any state-only Markov model has bounded predictive value beyond ~3 days; long-horizon forecasters must use richer inputs (persistence in continuous variables, spatial signal, dynamical forecasts) or fall back to climatology.

### O4: NWS forecast text products only reach approximately six days ahead
- **Statement**: The NWS `forecast_snapshots` product issued at 16:05 UTC daily covers 14 periods (today + 13 day/night periods), reaching to the morning of day +6 in MDT.
- **Evidence**: Empirical inspection of `weather.db.forecast_snapshots`; documented in §2 and §6.4 of paper.
- **Implication**: Without GFS/NBM hourly extension, h=7 NWS regime forecasts are not directly available; ML and Markov forecasts cannot be blended with NWS at h=7.

### O5: Default scikit-learn GBM probabilities are already well calibrated for our 9-class target
- **Statement**: The base HistGradientBoostingClassifier without isotonic post-calibration achieves ECE in the 0.4-1.5% range on the 2023-2025 test set across all three horizons. After isotonic calibration, ECE remains 0.8-1.5%.
- **Evidence**: `evidence/tables/test_metrics_h1.md`, `test_metrics_h3.md`, `test_metrics_h7.md`.
- **Implication**: Isotonic calibration provides marginal value here; the base model's training objective (multinomial cross-entropy) plus modest regularization yields naturally calibrated outputs.

### O6: Empirical NWS forecasts contain dynamical information beyond what statistical features can capture
- **Statement**: On a 112-day winter-spring 2026 backtest, pure NWS regime predictions (Brier 0.541 at h=1) outperform the pure ML model (Brier 0.528 at h=1 in this window) on top-1 accuracy (63% vs 60%) by 3 percentage points.
- **Evidence**: `evidence/tables/blend_results.md` rows w=0.0 and w=1.0.
- **Implication**: NWS-derived information is not redundant with our 25 history-based features; an ensemble approach can exploit both.

## Gaps

### G1: No simple, calibrated probabilistic regime forecaster for KCOS
- **Statement**: Public NWS products give worded forecasts and PoP, but not joint probability distributions over a categorical regime that is decision-relevant for local applications (irrigation skip, AC pre-cool).
- **Caused by**: O1 (regime forecasting is an under-deployed application); O2 (class imbalance demands careful calibration).
- **Existing attempts**: Markov-rainfall and HMM models (RW05, RW06) target precipitation occurrence only; NWP postprocessing (RW07, RW08) targets continuous variables.
- **Why they fail**: They do not produce a small-cardinality joint distribution over (temperature tier, precipitation tier) that supports head-tail decision rules.

### G2: State-only Markov models cannot exploit continuous antecedent signal
- **Statement**: A first-order chain on 9 states ignores numerical temperatures, antecedent precipitation totals, and DOY-aware climatology beyond what is already absorbed into the state definition.
- **Caused by**: O3 (chain mixes fast; remaining signal beyond h=3 lives in continuous features and spatial context).
- **Existing attempts**: Higher-order chains, hidden-state models.
- **Why they fail**: Combinatorial explosion in state space and weak generalization on imbalanced minority states.

### G3: ML and NWS forecasts are typically presented in isolation
- **Statement**: Operational NWS products are not blended with statistical forecasts trained on the same site's history, so each product loses the complementary signal of the other.
- **Caused by**: O4 (NWS reach asymmetry: short-range strong, longer-range coarser); O6 (NWS adds genuine signal at h=1).
- **Existing attempts**: NWP postprocessing literature blends models with observations but rarely combines a deployed deterministic NWS forecast with a site-specific GBM at inference time.
- **Why they fail**: Implementation friction; lack of evaluation harness for downstream consumers.

## Key Insight
- **Insight**: A first-order Markov chain on a 9-state DOY-relative regime mixes within ~3 days, so its predictive content is concentrated at h=1-3; gradient-boosting on continuous + spatial features extends predictive content to h=7; an inference-time linear pool with the operational NWS forecast captures complementary dynamical information that history-based features cannot infer at h=1.
- **Derived from**: O1, O3, O5, O6.
- **Enables**: A staged forecasting pipeline (Markov for diagnostic ceiling, ML for general-purpose probabilities, blend for short-range gains) that is reproducible from public ACIS data and the NWS API.

## Assumptions
- A1: Daily climate at KCOS is approximately stationary in DOY-relative regimes over 1948-2025; 78 years of training data are exchangeable after seasonality is removed by the DOY tercile transformation.
- A2: NWS forecast text products at 16:05 UTC represent the operational best-available short-range forecast; later same-day issuances would not materially change the relative comparison.
- A3: Linear-pool blending captures the bulk of the joint information available from ML and NWS; non-linear stacking is left for future work.
- A4: The 2023-2025 test set is a representative holdout for KCOS; calibration drift between training-era and test-era climate is small relative to model variance.
- A5: ACIS daily climate values are accurate to the nearest unit; trace precipitation is interchangeable with zero for our purposes (handled by the dry-tier threshold of 0.005").
