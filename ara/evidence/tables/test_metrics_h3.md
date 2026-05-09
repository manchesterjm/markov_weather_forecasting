# Table 2 (h=3 rows): Test-set metrics at horizon h=3 days

- **Source**: Table 2 in paper, §6.1; h=3 rows only.
- **Caption**: "Test-set metrics, KCOS regimes, 2023-01-01 to 2025-12-31 (n=1,096). ECE = expected calibration error with 10 equal-width bins."
- **Extraction type**: derived_subset
- **Derived from**: Table 2 in paper §6.1.

| Model                       | Top-1 acc. | Brier | log-loss | ECE   |
|-----------------------------|-----------:|------:|---------:|------:|
| Persistence                 |    25.4%   | 1.479 |    5.158 | 0.164 |
| Climatology                 |    39.0%   | 0.773 |    1.762 | 0.016 |
| Markov chain                |    35.7%   | 0.773 |    1.776 | 0.012 |
| ML KCOS-only (78 yr)        |    40.1%   | 0.761 |    2.066 | 0.009 |
| ML 3-neighbor (default)     |    39.4%   | 0.766 |    1.985 | 0.011 |
| ML+NWS blend (w=0.3, n=112) |    62.5%   | 0.523 |        — |     — |

**Notes:**
- The ML 3-neighbor variant is the default model architecture trained for the full paper.
- The h=3 ML KCOS-only Top-1 is slightly higher than the 3-neighbor variant (40.1% vs 39.4%), but Brier scores are within noise.
- Persistence performs particularly poorly at h=3 (25.4% Top-1) because anchoring to the as-of state stops being informative quickly.
- Climatology nearly matches Markov chain at h=3, consistent with the chain's near-mixing by this horizon.
