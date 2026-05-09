# Table 3: Live forecast on 2026-05-09 (production model)

- **Source**: Table 3, §7.1 of paper.
- **Caption**: "Live forecast on 2026-05-09 (production model). For each target date, the ML model's top-3 states with probabilities and the NWS forecast's 9-state classification."
- **Extraction type**: raw_table

## Anchor state

As-of date: 2026-05-08. Observed state: norm-dry (T_max = 69°F, T_min = 41°F, precip = 0.0").

## Production-model probabilistic forecast (calibrated, 3-neighbor)

| Target            | h | Top-1 (p)        | Top-2 (p)        | Top-3 (p)         | P(any precip) |
|-------------------|---|------------------|------------------|-------------------|---------------|
| 2026-05-09 (Sat)  | 1 | warm-dry (0.44)  | norm-dry (0.38)  | norm-light (0.08) |          0.15 |
| 2026-05-11 (Mon)  | 3 | warm-dry (0.40)  | norm-dry (0.22)  | norm-light (0.08) |          0.31 |
| 2026-05-15 (Fri)  | 7 | warm-dry (0.37)  | norm-dry (0.23)  | cold-heavy (0.10) |          0.33 |

## NWS 6-day forecast (issued 2026-05-09T16:05:01Z)

| Date          | Day | Hi (°F) | Lo (°F) | PoP (%) | NWS regime  | Forecast text                            |
|---------------|-----|--------:|--------:|--------:|-------------|------------------------------------------|
| 2026-05-09    | Sat |      65 |      37 |      52 | norm-light  | Mostly Sunny then Chance T-storms        |
| 2026-05-10    | Sun |      61 |      39 |      13 | cold-dry    | Sunny                                    |
| 2026-05-11    | Mon |      77 |      47 |       3 | warm-dry    | Sunny                                    |
| 2026-05-12    | Tue |      78 |      49 |       9 | warm-dry    | Mostly Sunny                             |
| 2026-05-13    | Wed |      81 |      52 |      20 | warm-dry    | Sunny then Slight Chance T-storms        |
| 2026-05-14    | Thu |      75 |      47 |      36 | warm-light  | Mostly Sunny then Chance T-storms        |
| 2026-05-15    | Fri |      73 |      47 |      31 | warm-light  | Sunny then Chance T-storms               |

## Per-target ML vs NWS comparison

| Target           | h | ML top-1 (p)        | ML p(NWS pick) | NWS regime  | Match?       |
|------------------|---|---------------------|---------------:|-------------|--------------|
| 2026-05-09 Sat   | 1 | warm-dry (0.44)     |          0.078 | norm-light  | disagree     |
| 2026-05-11 Mon   | 3 | warm-dry (0.40)     |          0.396 | warm-dry    | agree        |
| 2026-05-15 Fri   | 7 | warm-dry (0.37)     |          0.046 | warm-light  | disagree     |

The 5/9 today disagreement and 5/15 disagreement correspond to convective-thunderstorm forecasts that NWS dynamical models can capture but the ML history-only features cannot. The 5/11 agreement corresponds to a stable high-pressure ridge day.
