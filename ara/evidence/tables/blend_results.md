# NWS blend backtest: Brier and top-1 vs ML weight w

- **Source**: §6.4 of paper; Figure 6.
- **Caption**: "Inference-time linear pool over a 2026-01-09 to 2026-05-01 backtest window (n=112 per horizon). Pure NWS at w=0; pure ML at w=1."
- **Extraction type**: raw_table
- **Backtest window**: 2026-01-09 to 2026-05-01 (n=112 per horizon).

## h = 1

| w   | Brier   | Top-1 (%) |
|-----|--------:|----------:|
| 0.0 |  0.5406 |     63.4  |
| 0.1 |  0.5150 |     63.4  |
| 0.2 |  0.4948 |     63.4  |
| 0.3 |  0.4801 |     65.2  |
| 0.4 |  0.4708 |     64.3  |
| **0.5** | **0.4668** | **66.1** |
| 0.6 |  0.4683 |     68.8  |
| 0.7 |  0.4752 |     67.0  |
| 0.8 |  0.4876 |     65.2  |
| 0.9 |  0.5053 |     60.7  |
| 1.0 |  0.5284 |     59.8  |

Optimal weight: w*=0.5 (minimum Brier 0.4668, top-1 66.1%). Pure-NWS Brier 0.5406; pure-ML Brier 0.5284. Blend gain over best individual: −0.062 Brier vs ML, −0.074 Brier vs NWS.

## h = 3

| w   | Brier   | Top-1 (%) |
|-----|--------:|----------:|
| 0.0 |  0.5399 |     62.5  |
| 0.1 |  0.5294 |     62.5  |
| 0.2 |  0.5236 |     62.5  |
| **0.3** | **0.5226** | **62.5** |
| 0.4 |  0.5262 |     61.6  |
| 0.5 |  0.5346 |     62.5  |
| 0.6 |  0.5477 |     60.7  |
| 0.7 |  0.5655 |     58.9  |
| 0.8 |  0.5880 |     56.2  |
| 0.9 |  0.6153 |     58.0  |
| 1.0 |  0.6472 |     58.0  |

Optimal weight: w*=0.3 (minimum Brier 0.5226). Pure-NWS Brier 0.5399; pure-ML Brier 0.6472. Blend gain over best individual: −0.124 Brier vs ML, −0.017 Brier vs NWS.

## Summary

| Horizon | Pure ML Brier | Pure NWS Brier | Best-blend Brier | w*  | Blend Top-1 |
|---------|--------------:|---------------:|-----------------:|----:|------------:|
| h=1     |        0.5284 |         0.5406 |           0.4668 | 0.5 |       66.1% |
| h=3     |        0.6472 |         0.5399 |           0.5226 | 0.3 |       62.5% |
| h=7     | not evaluable | not evaluable  |     not evaluable |  —  |          —  |

Optimal w decreases monotonically with horizon (0.5 → 0.3), consistent with the dynamical-forecast advantage compounding over time.
