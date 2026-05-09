# Algorithm

## Mathematical Formulation

### State classification (per station)

Let $T_{\max,t}$, $T_{\min,t}$, $P_t$ be the daily maximum and minimum temperature (°F) and precipitation (in.) for day $t$. Define $\bar T_t = (T_{\max,t} + T_{\min,t}) / 2$.

For the station's training window, build DOY-relative tercile thresholds $q^{1/3}_d, q^{2/3}_d$ for each DOY $d \in \{1, \ldots, 366\}$ using a 31-day centered window:

$$
q^{1/3}_d = \mathrm{Quantile}_{1/3}\bigl(\{\bar T_t : |\mathrm{DOY}(t) - d| \leq 15, t \in \mathrm{train}\}\bigr),
\qquad
q^{2/3}_d = \mathrm{Quantile}_{2/3}\bigl(\{\ldots\}\bigr).
$$

Then assign tier indices:

$$
\tau_t = \begin{cases} 0 & \bar T_t < q^{1/3}_{\mathrm{DOY}(t)} \\ 1 & q^{1/3}_{\mathrm{DOY}(t)} \leq \bar T_t < q^{2/3}_{\mathrm{DOY}(t)} \\ 2 & \bar T_t \geq q^{2/3}_{\mathrm{DOY}(t)} \end{cases},
\qquad
\pi_t = \begin{cases} 0 & P_t \leq 0.005 \\ 1 & 0.005 < P_t \leq 0.10 \\ 2 & P_t > 0.10 \end{cases},
\qquad
s_t = 3\tau_t + \pi_t.
$$

### Markov transition matrix

For Laplace constant $\alpha = 0.5$:

$$
M_{ij} = \frac{N_{ij} + \alpha}{\sum_{k=0}^{8} (N_{ik} + \alpha)}, \quad N_{ij} = \bigl|\{(s_t, s_{t+1}) : s_t = i, s_{t+1} = j, t \in \mathrm{train}\}\bigr|.
$$

The h-step transition is $M^h$ (matrix power). The stationary distribution $\pi^*$ satisfies $\pi^{*\top} M = \pi^{*\top}$, recovered as the left eigenvector of $M$ corresponding to eigenvalue 1.

Mixing time in total-variation:

$$
t_{\mathrm{mix}}(\varepsilon) = \min\bigl\{ t : \max_{i} \tfrac{1}{2}\sum_{j} |M^t_{ij} - \pi^*_j| \leq \varepsilon \bigr\}.
$$

### GBM training (per horizon $h$)

Multinomial cross-entropy:

$$
L = -\sum_n \sum_c y_{n,c} \log p_{n,c}, \quad p_{n,c} = \mathrm{softmax}(f_c(x_n)).
$$

Per iteration $m$:

1. Compute $p_{n,c}^{(m)}$ from current ensemble $f^{(m-1)}$.
2. Pseudo-residual $r_{n,c}^{(m)} = y_{n,c} - p_{n,c}^{(m)}$ (negative gradient).
3. For each class $c$, fit regression tree $\mathrm{tree}_c^{(m)}$ to predict $r_{:,c}^{(m)}$, with histogram split-finding.
4. Update: $f_c^{(m)}(x) = f_c^{(m-1)}(x) + \eta \cdot \mathrm{tree}_c^{(m)}(x)$.

Stop when validation log-loss has not improved for 10 iterations.

### NWS soft conversion

Given NWS day-period $T^F_{\max}$, night-period $T^F_{\min}$, max-of-day-and-night $\mathrm{PoP}$, and the inferred temperature tier $\hat\tau$ from $\bar T^F = (T^F_{\max} + T^F_{\min})/2$ against the same DOY thresholds:

$$
\Pr_{\mathrm{NWS}}(\pi = 0) = 1 - \mathrm{PoP}, \quad
\Pr_{\mathrm{NWS}}(\pi = 1) = \mathrm{PoP}\cdot(1-\hat\beta), \quad
\Pr_{\mathrm{NWS}}(\pi = 2) = \mathrm{PoP}\cdot\hat\beta,
$$

with $\hat\beta = 0.396$ (training climatology of $\Pr(P > 0.10 \mid P > 0.005)$).

For temperature tier:
$\Pr_{\mathrm{NWS}}(\tau = \hat\tau) = 0.80$, $\Pr(\tau = \hat\tau \pm 1) = 0.15$, $\Pr(\tau = \hat\tau \pm 2) = 0.05$ (re-normalized when $\hat\tau$ is at the edge).

Joint: $\Pr_{\mathrm{NWS}}(s = 3\tau + \pi) = \Pr(\tau)\Pr(\pi)$, then re-normalize over the 9 states.

### Linear-pool blend

$$
\Pr_{\mathrm{blend}}(s_{t+h} = c) = w \cdot \Pr_{\mathrm{ML}}(c) + (1-w) \cdot \Pr_{\mathrm{NWS}}(c), \quad w \in [0, 1].
$$

The single weight $w$ is selected by grid search over $\{0, 0.1, \ldots, 1.0\}$ minimizing mean Brier on a backtest window.

## Pseudocode

```
function train_pipeline(rows_kcos, rows_neighbors, train_end, val_start, val_end):
    # State classification
    terciles_kcos = build_doy_terciles(filter(rows_kcos, date <= train_end))
    classify_in_place(rows_kcos, terciles_kcos)
    for sid, rows in rows_neighbors:
        terciles[sid] = build_doy_terciles(filter(rows, date <= train_end))
        classify_in_place(rows, terciles[sid])

    # Markov baseline
    M = fit_transitions_with_laplace(rows_kcos, train_end, alpha=0.5)
    clim = fit_doy_climatology(rows_kcos, train_end, window=31)

    # Feature matrix
    X, valid_idx = build_features(rows_kcos, rows_neighbors, doy_climatology_temp(rows_kcos, train_end))
    train_mask, val_mask = date_masks(valid_idx, train_end, val_start, val_end)

    models = {}
    for h in [1, 3, 7]:
        y, target_mask = targets_for_horizon(rows_kcos, valid_idx, h)
        # Train base GBM
        clf = HistGradientBoostingClassifier(
            max_depth=3, max_leaf_nodes=15, learning_rate=0.0156,
            l2_regularization=10.0, min_samples_leaf=10, max_iter=600,
            categorical_features=[0,1,2,15,16,19,22],
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=10,
            random_state=42)
        clf.fit(X[train_mask & target_mask], y[train_mask & target_mask])
        # Calibrate
        cal = CalibratedClassifierCV(FrozenEstimator(clf), method='isotonic', cv=5)
        cal.fit(X[val_mask & target_mask], y[val_mask & target_mask])
        models[h] = cal

    return models, M, clim, terciles


function predict_blend(models, M, h, ml_features, nws_forecast, terciles_kcos, w):
    # ML prediction
    p_ml = models[h].predict_proba(ml_features)[0]  # 9-vector
    # NWS soft conversion
    p_nws = nws_to_probs(nws_forecast, target_doy, terciles_kcos, p_heavy_given_wet=0.396)  # 9-vector
    # Linear pool
    return w * p_ml + (1 - w) * p_nws
```

## Complexity

- **Training (per horizon)**: O(n_train · (n_iter_actual) · n_features · log(n_bins)) for HistGBM. With n_train ≈ 26,500, n_features = 25, n_bins = 256, n_iter_actual ≤ 600 (typically much less due to early stopping), single-threaded fit completes in seconds on a modern CPU.
- **Calibration**: O(n_cal · n_classes) for isotonic regression per class. With n_cal ≈ 730 and 9 classes, ~6,500 isotonic fit operations; trivial.
- **Inference**: O(n_iter_actual · max_depth) per sample per horizon ≈ 1,800 operations for h=1 ≤ 600 iters · depth 3 = ~1,800 nodes traversed × 9 class trees ≈ 16,000 ops. Sub-millisecond per forecast.
- **Markov fit**: O(n_pairs) for counting + O(n_states^2) for normalization = O(26,500) + O(81). Eigendecomposition of 9×9 is O(9^3) = trivial.

## Step-by-Step Explanation

1. **Ingest**: Pull ACIS daily T_max, T_min, P for KCOS + 3 neighbors. Cache locally to avoid repeated API hits.
2. **Classify**: Per-station DOY-relative tercile thresholds remove seasonal nonstationarity from the temperature dimension; the precipitation tier uses fixed thresholds.
3. **Markov fit**: Count contiguous-day transitions; Laplace-smooth; eigendecompose for stationary and mixing time.
4. **Feature build**: 16 KCOS features (state lags, T_max/T_min lags, precip lags, antecedent precip, anomaly, doy_sin/doy_cos, month) + 9 neighbor features (state, T_max, precip per station). Categorical features at indices [0, 1, 2, 15, 16, 19, 22]. NaN allowed.
5. **GBM training**: One classifier per horizon, with early stopping on internal validation.
6. **Calibration**: Wrap base classifier in FrozenEstimator and fit isotonic on a separate validation slice (2021-2022 for evaluation; 2024-2026 for production).
7. **NWS conversion**: PoP→precip-tier vector, soft-spread temperature tier, joint product.
8. **Blend**: Linear pool with grid-searched scalar weight w.
