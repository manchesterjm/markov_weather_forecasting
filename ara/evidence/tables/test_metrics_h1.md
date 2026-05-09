# Table 2 (h=1 rows): Test-set metrics, KCOS regimes, 2023-01-01 to 2025-12-31 (n=1,096)

- **Source**: Table 2 in paper, §6.1 ("Test-set metrics, KCOS regimes, 2023-01-01 to 2025-12-31"); h=1 rows only.
- **Caption**: "Test-set metrics, KCOS regimes, 2023-01-01 to 2025-12-31 (n=1,096). ECE = expected calibration error with 10 equal-width bins."
- **Extraction type**: derived_subset (h=1 slice of Table 2)
- **Derived from**: Table 2 in paper §6.1.

| Model                       | Top-1 acc. | Brier | log-loss | ECE   |
|-----------------------------|-----------:|------:|---------:|------:|
| Persistence                 |    39.7%   | 1.195 |    4.169 | 0.132 |
| Climatology                 |    38.8%   | 0.774 |    1.764 | 0.016 |
| Markov chain                |    44.5%   | 0.684 |    1.531 | 0.009 |
| ML KCOS-only (78 yr)        |    48.7%   | 0.673 |    1.643 | 0.012 |
| ML 3-neighbor (default)     |    50.4%   | 0.647 |    1.657 | 0.009 |
| ML+NWS blend (w=0.5, n=112) |    66.1%   | 0.467 |        — |     — |

**Notes:**
- "ML 3-neighbor (default)" uses scikit-learn HistGradientBoostingClassifier defaults plus the 25-feature multi-station feature matrix; calibrated by isotonic regression on the 2021-2022 validation slice.
- ML+NWS blend row is evaluated on a separate 112-day winter-spring 2026 backtest, not the full 1,096-day test set; the n=1,096 column header does NOT apply to that row.
- log-loss and ECE are not reported for the blend row because the comparison is reported separately in the blend backtest table.
- Tuned-hyperparameter ML calibrated metrics at h=1 (50.0% top-1, Brier 0.652) are within noise of the default and are reported as a row of Table 2 in the full paper (omitted here for compactness).
