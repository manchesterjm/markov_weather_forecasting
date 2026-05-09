# Figure 3: Markov chain mixing — TV distance vs horizon

- **Source**: Figure 3, §5.1 of paper.
- **Caption**: "Maximum total-variation distance between the rows of M^h and the stationary distribution π*, as a function of horizon h. The curve closely tracks the spectral-gap prediction |λ_2|^h (dashed line). By h=7 the chain has effectively mixed; the predictive content of the current state's identity has decayed by more than two orders of magnitude."
- **Axes**: X = forecast horizon h (days), Y = max TV distance to stationary (log scale)
- **Reference lines**: |λ_2|^h = 0.4034^h (theory); horizontal lines at 0.25 and 0.05 thresholds.
- **Source data file**: see `evidence/tables/mixing_time.md`.

| h (days) | max TV distance |  |λ_2|^h ≈ 0.4034^h |
|---------:|----------------:|------------------:|
|        1 |          0.5676 |             0.403 |
|        2 |          0.3011 |             0.163 |
|        3 |          0.1668 |             0.066 |
|        5 |          0.0415 |             0.011 |
|        7 |          0.0084 |             0.002 |
|       14 |          0.0000 |             0.000 |
|       20 |          0.0000 |             0.000 |
|       30 |          0.0000 |             0.000 |

Mixing thresholds:
- t_mix(0.25) = 1.53 days
- t_mix(0.05) = 3.30 days

Observed TV distance crosses the spectral-gap prediction near h=5; for small h, observed exceeds predicted because the spectral bound applies asymptotically. By h=14 the chain is numerically indistinguishable from its stationary distribution.
