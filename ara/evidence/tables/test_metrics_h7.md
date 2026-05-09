# Table 2 (h=7 rows): Test-set metrics at horizon h=7 days

- **Source**: Table 2 in paper, §6.1; h=7 rows only.
- **Caption**: "Test-set metrics, KCOS regimes, 2023-01-01 to 2025-12-31 (n=1,096). ECE = expected calibration error with 10 equal-width bins."
- **Extraction type**: derived_subset
- **Derived from**: Table 2 in paper §6.1.

| Model                       | Top-1 acc. | Brier | log-loss | ECE   |
|-----------------------------|-----------:|------:|---------:|------:|
| Persistence                 |    26.4%   | 1.459 |    5.088 | 0.162 |
| Climatology                 |    39.2%   | 0.773 |    1.761 | 0.017 |
| Markov chain                |    39.9%   | 0.778 |    1.792 | 0.019 |
| ML KCOS-only (78 yr)        |    39.8%   | 0.760 |    1.847 | 0.011 |
| ML 3-neighbor (default)     |    39.0%   | 0.766 |    1.857 | 0.011 |
| ML+NWS blend                | not evaluable; NWS reach ≤ 6 days |||||

**Notes:**
- All non-persistence models cluster within 1 percentage point top-1 at h=7. This is the predictability ceiling implied by the spectral-gap mixing-time analysis (the chain has effectively mixed by h=7, max TV distance 0.008).
- Markov chain has slightly higher ECE at h=7 (0.019) than the calibrated ML model (0.011), consistent with smoothing being less effective for nearly-mixed distributions.
- The blend row is unavailable because NWS forecast_snapshots only reach approximately 6 days ahead.
- ML KCOS-only marginally outperforms ML 3-neighbor at h=7 (39.8% vs 39.0% top-1), suggesting neighbor-station features provide little value beyond the chain's mixing horizon.
