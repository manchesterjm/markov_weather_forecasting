# Related Work

## RW01: Markov, A. A. (1906)
- **DOI**: n/a (English translation: Hayes, B., American Scientist, 2013)
- **Type**: imports
- **Delta**:
  - What changed: Establishes that dependent stochastic events still admit a law of large numbers, refuting the necessity of independence.
  - Why: Foundational result enabling all subsequent Markov-chain modeling.
- **Claims affected**: C02
- **Adopted elements**: First-order Markov chain on a discrete state space; the very framework of state transition probabilities.

## RW02: Metropolis & Ulam (1949) — Monte Carlo
- **DOI**: 10.1080/01621459.1949.10483310
- **Type**: extends
- **Delta**:
  - What changed: Generalized Markov chains to physical-system simulation (neutron transport at Los Alamos), seeding the Monte Carlo method.
  - Why: Showed Markov-chain machinery can solve otherwise intractable continuous-state problems by sampling.
- **Claims affected**: (motivational, not directly operationalized)
- **Adopted elements**: General-purpose Markov-chain reasoning culture.

## RW03: Page, Brin, Motwani & Winograd (1999) — PageRank
- **DOI**: Stanford InfoLab Tech Report 1999-66
- **Type**: extends
- **Delta**:
  - What changed: Applied stationary-distribution analysis of a Markov chain on the web's link graph to rank pages by long-run visit frequency.
  - Why: Demonstrated that the dominant eigenvector of a transition matrix is operationally meaningful at internet scale.
- **Claims affected**: (motivational; supports the spectral-analysis approach in C02)
- **Adopted elements**: Stationary-distribution interpretation; spectral methods.

## RW04: Veritasium (Muller, 2025) — Popular survey
- **DOI**: YouTube KZeIEiBrT_w
- **Type**: imports (popular framing)
- **Delta**:
  - What changed: Surveys the historical arc from Markov 1906 through PageRank and into modern LLMs as token-level Markov-attention systems.
  - Why: Provides the conceptual contrast that motivated this work — can the same machinery underwrite household-scale prognostication?
- **Claims affected**: (motivational; not a load-bearing technical citation)
- **Adopted elements**: 9-bucket regime intuition (3 temp × 3 precip).

## RW05: Gabriel & Neumann (1962) — Markov rainfall
- **DOI**: 10.1002/qj.49708837511
- **Type**: imports
- **Delta**:
  - What changed: First-order Markov-chain model of daily wet/dry occurrence at Tel Aviv.
  - Why: Established the precedent of categorical-occurrence Markov models in meteorology.
- **Claims affected**: C01, C02
- **Adopted elements**: Categorical state encoding for daily weather.

## RW06: Zucchini & Guttorp (1991) — HMM precipitation
- **DOI**: 10.1029/91WR01278
- **Type**: extends
- **Delta**:
  - What changed: Extended Markov rainfall to a hidden-state space-time model with Gaussian emissions.
  - Why: Demonstrated how to add latent dynamics to discrete-state weather models.
- **Claims affected**: (background; not directly operationalized — we use observed states)
- **Adopted elements**: Conceptual recognition that hidden state could be added.

## RW07: Messner, Mayr & Zeileis (2017) — Boosting NWP postprocessing
- **DOI**: 10.1175/MWR-D-16-0088.1
- **Type**: imports
- **Delta**:
  - What changed: Used non-homogeneous boosting to select predictors from NWP ensembles for site-specific calibration.
  - Why: Pioneered gradient boosting for downscaling NWP.
- **Claims affected**: (methodological precedent for C01, C03)
- **Adopted elements**: Boosting as an effective regression-by-classification framework on tabular weather features.

## RW08: Rasp & Lerch (2018) — NN postprocessing
- **DOI**: 10.1175/MWR-D-18-0187.1
- **Type**: baseline
- **Delta**:
  - What changed: Demonstrated neural networks for ensemble-postprocessing of temperature forecasts.
  - Why: Establishes a competing methodology to gradient-boosted postprocessing.
- **Claims affected**: (alternative architecture; not directly tested in this work)
- **Adopted elements**: None directly; cited for methodological context.

## RW09: Gneiting, Balabdaoui & Raftery (2007) — Probabilistic forecasts
- **DOI**: 10.1111/j.1467-9868.2007.00587.x
- **Type**: imports
- **Delta**:
  - What changed: Established calibration and sharpness as the dual lens for probabilistic-forecast quality.
  - Why: Provides the theoretical grounding for our use of Brier and ECE.
- **Claims affected**: C01, C09
- **Adopted elements**: Brier score as proper scoring rule; reliability/sharpness decomposition framework.

## RW10: Thorarinsdottir & Gneiting (2010) — Wind ensemble postprocessing
- **DOI**: 10.1111/j.1467-985X.2009.00616.x
- **Type**: imports
- **Delta**:
  - What changed: Heteroscedastic censored regression for wind-speed ensemble postprocessing.
  - Why: Concrete example of NWP postprocessing with proper scoring rules.
- **Claims affected**: (methodological precedent)
- **Adopted elements**: Conceptual approach to combining model output with observations.

## RW11: Chen & Guestrin (2016) — XGBoost
- **DOI**: 10.1145/2939672.2939785
- **Type**: imports
- **Delta**:
  - What changed: Pioneered scalable histogram-based gradient boosting; engineering tricks (sparsity-aware split-finding, regularization) made GBM the de-facto tabular baseline.
  - Why: Foundation of modern HistGBM family.
- **Claims affected**: C01, C04
- **Adopted elements**: Histogram-based split-finding (used by sklearn and LightGBM); l2 regularization on leaf values.

## RW12: Ke et al. (2017) — LightGBM
- **DOI**: NIPS 2017 (lightgbm Github 24M+ downloads)
- **Type**: extends
- **Delta**:
  - What changed: Gradient-based one-side sampling (GOSS) and exclusive feature bundling (EFB) for further GBM speedup; native categorical handling.
  - Why: Set the practical bar for tabular GBM performance.
- **Claims affected**: (informational; supports C04)
- **Adopted elements**: LightGBM as the alternative GBM tested in our LightGBM swap experiment.

## RW13: Shwartz-Ziv & Armon (2022) — Tabular DL not all you need
- **DOI**: 10.1016/j.inffus.2021.11.011
- **Type**: bounds
- **Delta**:
  - What changed: Empirical demonstration that gradient boosting consistently meets or exceeds deep learning on tabular benchmarks across many domains.
  - Why: Justifies our choice of GBM over a neural-net architecture.
- **Claims affected**: (architectural justification)
- **Adopted elements**: Reasoning for not investing in TabNet/FT-Transformer baselines.

## RW14: Zadrozny & Elkan (2001) — Isotonic calibration
- **DOI**: 10.1007/3-540-47887-6_57 (ICML)
- **Type**: imports
- **Delta**:
  - What changed: Proposed isotonic regression for non-parametric calibration of decision-tree and naive-Bayes classifiers.
  - Why: Defines the calibration method we use.
- **Claims affected**: C09
- **Adopted elements**: Isotonic regression for post-hoc calibration; one-vs-rest multi-class extension.

## RW15: Platt (1999) — Platt scaling
- **DOI**: Advances in Large Margin Classifiers, MIT Press 1999
- **Type**: baseline (alternative)
- **Delta**:
  - What changed: Proposed sigmoid mapping as a parametric calibration alternative.
  - Why: Reference baseline for calibration methods.
- **Claims affected**: (informational)
- **Adopted elements**: None directly; we use isotonic.

## RW16: Guo, Pleiss, Sun & Weinberger (2017) — NN calibration
- **DOI**: ICML 2017
- **Type**: extends
- **Delta**:
  - What changed: Demonstrated that modern (deep) classifiers can be confidently miscalibrated, despite high accuracy; introduced ECE as a standard metric.
  - Why: Establishes ECE as a metric we report.
- **Claims affected**: C09
- **Adopted elements**: ECE with 10-bin equal-width binning.

## RW17: Ranjan & Gneiting (2010) — Combining probability forecasts
- **DOI**: 10.1111/j.1467-9868.2009.00726.x
- **Type**: imports
- **Delta**:
  - What changed: Theoretical analysis of linear-pool, log-pool, and other combining rules in the proper-scoring-rule framework.
  - Why: Provides theoretical justification for using a linear pool as the ML+NWS combiner.
- **Claims affected**: C03, C07
- **Adopted elements**: Linear-pool form $w \cdot P_1 + (1-w) \cdot P_2$.

## RW18: Gneiting & Ranjan (2013) — Combining predictive distributions
- **DOI**: 10.1214/13-EJS823
- **Type**: extends
- **Delta**:
  - What changed: Extended forecast combination theory to continuous predictive distributions; introduced spread-adjusted linear pools.
  - Why: More refined treatment of combination rules.
- **Claims affected**: (background)
- **Adopted elements**: Conceptual support for using a probabilistic combiner.

## RW19: ACIS (Applied Climate Information System)
- **DOI**: rcc-acis.org (web service)
- **Type**: imports (data source)
- **Delta**:
  - What changed: Provides programmatic access to NCEI/NOAA daily climate data with consistent station identifiers and missing-value codes.
  - Why: Sole source for the 78-year historical record used in this work.
- **Claims affected**: (infrastructure; supports all empirical claims)
- **Adopted elements**: ACIS StnData JSON endpoint for station-level retrieval.

## RW20: Pedregosa et al. (2011) — scikit-learn
- **DOI**: JMLR 12:2825-2830
- **Type**: imports (software)
- **Delta**:
  - What changed: Open-source ML library providing HistGradientBoostingClassifier, CalibratedClassifierCV, TimeSeriesSplit, RandomizedSearchCV.
  - Why: All experiments rely on its implementation.
- **Claims affected**: (infrastructure)
- **Adopted elements**: HistGradientBoostingClassifier defaults and FrozenEstimator pattern.
