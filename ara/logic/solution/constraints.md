# Constraints

## Boundary Conditions

- **Single-station classifier**: All hyperparameters, terciles, and the calibrated probabilistic model are specific to KCOS as the primary site. Generalizing to a different airport requires re-classification (per-station DOY terciles) and re-training; the architecture supports this directly via the `fetch_acis(station_id)` interface, but full multi-station train/test results are not reported in this paper.
- **Discrete 9-state target**: The output space is fixed at 3 temperature tiers × 3 precipitation tiers. A regression formulation on (T_max, T_min, P) jointly carries strictly more information; the regime formulation was chosen to mirror the categorical Markov-chain example popularized by [veritasium2025] and to support discrete decision rules.
- **Time-homogeneity of M**: The Markov transition matrix is fit globally without seasonal partitioning. The DOY-relative temperature tier removes the dominant seasonal nonstationarity, but residual precipitation seasonality (CO summer monsoon) is absorbed into the smoothing rather than modeled explicitly.
- **NWS forecast reach**: NWS `forecast_snapshots` covers approximately six days ahead; h=7 blending is therefore not directly evaluable. NBM hourly outputs reach 168 hours and could fill this gap with additional plumbing.
- **NWS history depth**: Local archive of `forecast_snapshots` and `digital_forecast` extends only to 2026-01-03. Training an ML model that ingests NWS forecasts as input features is therefore infeasible on the 78-year history; we adopted inference-time blending instead.

## Assumptions

- **A1: Stationarity in DOY-relative regimes** over 1948-2025. The 31-day DOY window absorbs intra-month variation; year-to-year climate trend is treated as exchangeable noise. Long-period climate change is below the resolution of this 9-state target.
- **A2: NWS 16:05 UTC issuance is representative**. Re-evaluating with morning, midday, or late-evening issuances would yield comparable but not identical numbers; the relative comparisons should hold.
- **A3: Linear pool captures most of the ML+NWS joint information**. Higher-capacity stacking (e.g., logistic-regression second-stage) would require a larger overlap between ML and NWS data than the 112-day window provides.
- **A4: 2023-2025 is a representative test era**. Concept drift between training (1948-2020) and test (2023-2025) is small relative to model variance. Concept drift over the next decade is unverified.
- **A5: Trace precipitation = zero**. ACIS reports trace as `T`; we map to 0.0 and let the dry-tier threshold (0.005") cleanly separate trace from light.

## Known Limitations

- **Test set noise at h=7**: With n=1,096 test samples and 9 classes, the standard error of top-1 accuracy is roughly $\sqrt{p(1-p)/n} \approx 1.5\%$. Differences smaller than this between models at h=7 are within noise.
- **Blend weight selected in-sample**: The optimal $w^*$ was chosen on the same 112 days used to score it. The Brier surface near $w^*$ is flat, so the in-sample bias is small, but a clean evaluation would use a held-out fold (which we do not have data for).
- **Class imbalance**: warm-heavy at 1.4% of training is rare; the calibration set (730 days for evaluation) yields ~10 warm-heavy samples, leading to high variance in isotonic fits for that class.
- **Temperature tier deterministic for NWS conversion**: We use a single inferred tier with soft mass spreading rather than integrating a posterior over the temperature distribution. NWS does publish probabilistic temperature distributions through the Probabilistic Quantitative Temperature Forecast (PQTF) but we do not consume it.
- **No regression target**: Continuous-target evaluation (RMSE, MAE on $T_{\max}$, etc.) is left for future work.
- **CPU-only training**: All experiments run on a single CPU; we do not exploit GPU acceleration. This is sufficient for the data scale (~26,000 training samples × 25 features) but limits scalability if the pipeline is extended to high-frequency or hourly targets.
- **Single random seed**: Hyperparameter search uses a single random seed (42) for the candidate sampler. Per-horizon search results are therefore not statistically independent.
- **Discrete blend weight grid**: The grid search over $w \in \{0, 0.1, \ldots, 1.0\}$ has resolution 0.1; finer resolution might shift $w^*$ slightly but the Brier surface is flat enough that this is unlikely to matter materially.
