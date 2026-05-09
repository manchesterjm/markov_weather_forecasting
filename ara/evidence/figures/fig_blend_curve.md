# Figure 6: Inference-time blend Brier vs ML weight w

- **Source**: Figure 6, §6.4 of paper.
- **Caption**: "Blend Brier as a function of ML weight w on the 2026 backtest window. Pure NWS at w=0, pure ML at w=1. The optimal blend weight shifts from w*=0.5 at h=1 to w*=0.3 at h=3: NWS receives relatively more weight as horizon increases, consistent with the dynamical forecast's advantage compounding over time."
- **Axes**: X = blend weight w on ML (0=pure NWS, 1=pure ML), Y = mean Brier score
- **Source data file**: see `evidence/tables/blend_results.md`.

| w   | h=1 Brier | h=3 Brier |
|----:|----------:|----------:|
| 0.0 |    0.5406 |    0.5399 |
| 0.1 |    0.5150 |    0.5294 |
| 0.2 |    0.4948 |    0.5236 |
| 0.3 |    0.4801 | **0.5226**|
| 0.4 |    0.4708 |    0.5262 |
| 0.5 | **0.4668**|    0.5346 |
| 0.6 |    0.4683 |    0.5477 |
| 0.7 |    0.4752 |    0.5655 |
| 0.8 |    0.4876 |    0.5880 |
| 0.9 |    0.5053 |    0.6153 |
| 1.0 |    0.5284 |    0.6472 |

(bold cell = best for that horizon)

The h=1 curve has its minimum at w=0.5 (both component models contribute equally); the h=3 curve is shifted toward NWS, with optimum at w=0.3 (NWS contributes 70% of the blend mass). Both curves are flat near their respective optima — Brier shifts by less than 0.005 within ±0.1 of w*.
