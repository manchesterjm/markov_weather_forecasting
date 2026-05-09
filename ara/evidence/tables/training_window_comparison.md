# Training-window comparison: 22 yr vs 78 yr

- **Source**: §5.3, §6.5 of paper.
- **Caption**: "Calibrated ML model performance with two different training-start dates. All other parameters held fixed."
- **Extraction type**: raw_table
- **Variant A (22 yr)**: Training start 2004-07-01.
- **Variant B (78 yr)**: Training start 1948-04-01.
- **Train end (both)**: 2020-12-31. Validation 2021-2022. Test 2023-2025.

## Calibrated ML 3-neighbor variant — top-1 accuracy (%)

| h | 22 yr | 78 yr | Δ (78 − 22) |
|---|------:|------:|------------:|
| 1 | 47.7  | 48.7  |       +1.0  |
| 3 | 37.0  | 40.1  |       +3.1  |
| 7 | 35.5  | 39.8  |       +4.3  |

## Calibrated ML 3-neighbor variant — Brier score

| h | 22 yr | 78 yr | Δ (78 − 22) |
|---|------:|------:|------------:|
| 1 | 0.682 | 0.673 |     −0.010  |
| 3 | 0.778 | 0.761 |     −0.017  |
| 7 | 0.784 | 0.760 |     −0.024  |

## Observations

- Largest improvement at h=7 (+4.3 pp top-1, −0.024 Brier).
- Markov chain experiences similar gains: h=7 top-1 35.6% (22 yr) → 39.9% (78 yr).
- Climatology baseline jumps dramatically from 32% to 39% top-1 at h=7 because DOY base rates are much better estimated with 78 years of data.
- Persistence is essentially unchanged because it uses no historical estimates beyond the current state.
