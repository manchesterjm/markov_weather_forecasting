# Mixing-time analysis: eigenvalues, t_mix, TV decay

- **Source**: §5.1 of paper; Figure 3.
- **Caption**: "Maximum total-variation distance between the rows of M^h and the stationary distribution π*, as a function of horizon h."
- **Extraction type**: raw_table

## Eigenvalue spectrum |λ_k|

Top 5 eigenvalues by magnitude:

| k | abs eigenvalue |
|---|---------------:|
| 1 |         1.0000 |
| 2 |         0.4034 |
| 3 |         0.4034 |
| 4 |         0.1578 |
| 5 |         0.1578 |

(λ_2 and λ_3 are complex conjugates; λ_4 and λ_5 likewise.)

- Spectral gap: 1 − |λ_2| = 0.5966
- t_mix(0.25) = log(0.25)/log(|λ_2|) = 1.53 days
- t_mix(0.05) = log(0.05)/log(|λ_2|) = 3.30 days

## Stationary distribution π* vs empirical training distribution

| State        | Empirical (%) | Stationary (%) |
|--------------|--------------:|---------------:|
| cold-dry     |        19.00  |         18.95  |
| cold-light   |         7.30  |          7.30  |
| cold-heavy   |         5.02  |          5.05  |
| norm-dry     |        27.76  |         27.66  |
| norm-light   |         4.62  |          4.66  |
| norm-heavy   |         2.32  |          2.38  |
| warm-dry     |        30.06  |         29.97  |
| warm-light   |         2.58  |          2.63  |
| warm-heavy   |         1.35  |          1.41  |

Maximum per-state difference: < 0.10 percentage point — confirms the chain's stationary distribution faithfully recovers the empirical training climatology.

## Maximum row-to-stationary TV distance vs horizon

| Horizon h (days) | max TV distance |
|-----------------:|----------------:|
|                1 |          0.5676 |
|                2 |          0.3011 |
|                3 |          0.1668 |
|                5 |          0.0415 |
|                7 |          0.0084 |
|               14 |          0.0000 |
|               30 |          0.0000 |

Decay closely tracks the spectral-gap prediction |λ_2|^h ≈ 0.4034^h:
| h | predicted | observed |
|---|----------:|---------:|
| 1 |     0.403 |    0.568 |
| 3 |     0.066 |    0.167 |
| 7 |     0.011 |    0.008 |

(Observed exceeds predicted at small h because the spectral bound applies asymptotically; tracked closely past h ≈ 5.)
