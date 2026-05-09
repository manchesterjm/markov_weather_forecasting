# Model Configuration

## State encoding

### state_id
- **Value**: $s = 3\tau + \pi$, $s \in \{0, ..., 8\}$
- **Rationale**: Encodes (temperature tier, precipitation tier) as a single integer to feed standard multinomial classifiers. The 3×3 grid is the smallest meaningful regime cardinality.
- **Search range**: not searched (alternatives: 4-bucket, 9-bucket without DOY tercile, sky-only NWS regimes).
- **Sensitivity**: high if changed (entire pipeline depends on the cardinality).
- **Source**: §4 of paper.

### temp_tier (τ)
- **Value**: 0=cold, 1=normal, 2=warm
- **Rationale**: Day-of-year-relative terciles using a 31-day centered window of training history.
- **Search range**: not searched.
- **Sensitivity**: medium. Wider window → smoother thresholds; narrower → noisier.
- **Source**: §4.

### precip_tier (π)
- **Value**: 0 if P ≤ 0.005", 1 if 0.005 < P ≤ 0.10", 2 if P > 0.10"
- **Rationale**: 0.005" treats trace as dry (matches ACIS convention); 0.10" is a meaningful daily-rain threshold for CO Front Range applications.
- **Search range**: not searched.
- **Sensitivity**: medium. Lowering 0.10" toward 0.05" would pull more days into the heavy tier.
- **Source**: §4.

## Feature schema (25 features)

### Indices and types
| Index | Name | Type | Description |
|-------|------|------|-------------|
| 0 | KCOS_state_t | categorical | Today's KCOS regime state |
| 1 | KCOS_state_t-1 | categorical | Yesterday's regime state |
| 2 | KCOS_state_t-2 | categorical | Day-before-yesterday's state |
| 3 | KCOS_Tmax_t | continuous | Today's max temperature (°F) |
| 4 | KCOS_Tmin_t | continuous | Today's min temperature (°F) |
| 5 | KCOS_avg_t | continuous | (Tmax + Tmin) / 2 |
| 6 | KCOS_Tmax_t-1 | continuous | Yesterday's max |
| 7 | KCOS_Tmin_t-1 | continuous | Yesterday's min |
| 8 | KCOS_precip_t | continuous | Today's precip (in.) |
| 9 | KCOS_precip_t-1 | continuous | Yesterday's precip |
| 10 | KCOS_precip_t-2 | continuous | Day-before precip |
| 11 | KCOS_precip_sum_7d | continuous | Past-7-day precip total |
| 12 | KCOS_Tmax_anom_t | continuous | Tmax minus DOY climatology of avg temp |
| 13 | doy_sin | continuous | sin(2π · DOY / 365.25) |
| 14 | doy_cos | continuous | cos(2π · DOY / 365.25) |
| 15 | month | categorical | 1-12 |
| 16 | KPUB_state_t | categorical | KPUB's regime state today (NaN if missing) |
| 17 | KPUB_Tmax_t | continuous | KPUB's max temp (NaN if missing) |
| 18 | KPUB_precip_t | continuous | KPUB's precip (NaN if missing) |
| 19 | KDEN_state_t | categorical | KDEN's regime state today |
| 20 | KDEN_Tmax_t | continuous | KDEN's max temp |
| 21 | KDEN_precip_t | continuous | KDEN's precip |
| 22 | KAPA_state_t | categorical | KAPA's regime state today |
| 23 | KAPA_Tmax_t | continuous | KAPA's max temp |
| 24 | KAPA_precip_t | continuous | KAPA's precip |

### categorical_features parameter
- **Value**: [0, 1, 2, 15, 16, 19, 22]
- **Rationale**: Indices marked above. HistGradientBoostingClassifier sorts categoricals by per-category gradient statistics (Fisher's exact-equivalent) for split-finding.
- **Sensitivity**: high if mis-set.

## Neighbor stations

### KPUB (Pueblo Memorial Airport)
- **Value**: ACIS station ID = "KPUB"
- **Rationale**: Long history (1954+, 26,245 valid days through 2026-05-08); ~40 mi south of KCOS.
- **Source**: ACIS.

### KDEN (Denver International)
- **Value**: ACIS station ID = "KDEN"
- **Rationale**: 1994+ (11,386 valid days); ~70 mi north of KCOS. Captures Front Range storm advection from north.
- **Source**: ACIS.

### KAPA (Centennial Airport)
- **Value**: ACIS station ID = "KAPA"
- **Rationale**: 1998+ (10,145 valid days); ~50 mi north of KCOS. Higher elevation (5,800 ft) than KCOS (6,182 ft) — different climatology.
- **Source**: ACIS.

## Markov chain parameters

### Laplace alpha
- **Value**: 0.5
- **Rationale**: Jeffreys prior; minimal disturbance to dominant transitions, ensures all 81 cells positive.
- **Sensitivity**: low.
- **Source**: §5.1.

### DOY climatology window
- **Value**: 31 days (centered)
- **Rationale**: Smooths year-over-year noise without erasing seasonal shoulder transitions.
- **Sensitivity**: medium.
- **Source**: §4, §5.1.

## NWS soft conversion parameters

### TEMP_MASS_TARGET / ADJACENT / FAR
- **Values**: 0.80 / 0.15 / 0.05
- **Rationale**: Conservative spread reflecting NWS Tmax forecast errors of ±2-5°F at h=1-3.
- **Sensitivity**: low.
- **Source**: §5.4.

### POP_DRY_MAX / POP_HEAVY_MIN (deterministic NWS ablation)
- **Values**: 30 / 70 (percent)
- **Rationale**: Used in `weather_markov_nws_oneshot.py` for deterministic NWS classification (not for soft conversion).
- **Sensitivity**: not relevant to main blending pipeline.
- **Source**: §6.5.

### p_heavy_given_wet
- **Value**: 0.396
- **Rationale**: Empirically estimated from training data; P(P > 0.10 | P > 0.005).
- **Sensitivity**: medium.
- **Source**: §5.4.

## Blend parameters

### w (ML weight in linear pool)
- **Value**: w*=0.5 at h=1, w*=0.3 at h=3
- **Rationale**: Optimal weights from grid search on the 112-day backtest minimizing Brier.
- **Search range**: {0.0, 0.1, 0.2, ..., 1.0}
- **Sensitivity**: low (Brier surface is flat near optimum).
- **Source**: §5.5, §6.4.
