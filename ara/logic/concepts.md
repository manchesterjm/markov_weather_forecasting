# Concepts

## Nine-state weather regime
- **Notation**: s_t ∈ {0, 1, ..., 8}, encoded as s_t = 3·τ_t + π_t.
- **Definition**: A categorical daily-state encoding combining a temperature tier τ_t ∈ {cold (0), normal (1), warm (2)} with a precipitation tier π_t ∈ {dry (0), light (1), heavy (2)}. The temperature tier is assigned by binning the day's average temperature (T_max+T_min)/2 against day-of-year-relative tercile thresholds estimated from a 31-day centered DOY window across all training years. The precipitation tier uses fixed thresholds: dry P ≤ 0.005", light 0.005 < P ≤ 0.10", heavy P > 0.10".
- **Boundary conditions**: Defined only for days with non-missing T_max, T_min, P_t. The DOY-relative formulation requires a station's own training history; states are not directly comparable across stations without re-classification.
- **Related concepts**: Day-of-year (DOY) climatology, transition matrix.

## Markov transition matrix M
- **Notation**: M ∈ [0,1]^{9×9}, with M_ij = P(s_{t+1} = j | s_t = i).
- **Definition**: A 9×9 row-stochastic matrix estimated from contiguous day-pair counts in the training set, with Laplace smoothing M_ij = (N_ij + α) / (Σ_k N_ik + 9α) where α = 0.5 and N_ij is the empirical count of (s_t = i, s_{t+1} = j).
- **Boundary conditions**: Assumes time-homogeneity (the same M applies year-round). Because the temperature tier is DOY-relative, the homogeneity holds for the temperature dimension; the precipitation dimension may exhibit weak seasonality (CO summer monsoon) absorbed into the smoothing.
- **Related concepts**: Stationary distribution, mixing time, n-step transition (M^h).

## Stationary distribution π*
- **Notation**: π* ∈ Δ^9, satisfying π*^T M = π*^T.
- **Definition**: The unique left eigenvector of M corresponding to eigenvalue 1, normalized to a probability simplex. For an irreducible aperiodic chain (which our Laplace-smoothed M is), π* equals the long-run frequency of states.
- **Boundary conditions**: Exists and is unique because M with α > 0 is strictly positive (irreducible and aperiodic). For finite-sample chains, π* matches the empirical training distribution to within Monte Carlo error.
- **Related concepts**: Markov transition matrix, mixing time.

## Mixing time t_mix(ε)
- **Notation**: t_mix(ε) = min{t : max_i ||M^t_{i,·} - π*||_TV ≤ ε}.
- **Definition**: The smallest horizon t such that, for every starting state i, the t-step row distribution M^t_{i,·} is within total-variation distance ε of the stationary distribution π*. Theoretically bounded by t_mix(ε) ≤ log(ε)/log(|λ_2|), where |λ_2| is the second-largest eigenvalue magnitude.
- **Boundary conditions**: Defined only for irreducible aperiodic chains. The 0.25 and 0.05 thresholds are conventional in Markov-chain mixing-time literature.
- **Related concepts**: Spectral gap, total-variation distance, predictability ceiling.

## Multi-class Brier score
- **Notation**: BS = (1/N) Σ_n Σ_c (p_n,c - y_n,c)^2, where y_n is the one-hot label.
- **Definition**: A proper scoring rule for probabilistic categorical forecasts equal to the mean squared error between predicted probabilities and one-hot indicators. Decomposes as BS = REL - RES + UNC (reliability minus resolution plus uncertainty); strictly proper, lower is better.
- **Boundary conditions**: Range [0, 2] for 9-class targets when using full one-hot vs uniform prediction; perfect prediction yields BS = 0.
- **Related concepts**: Log-loss, expected calibration error, reliability.

## Expected Calibration Error (ECE)
- **Notation**: ECE = Σ_b (n_b / N) |conf_b - acc_b|.
- **Definition**: A binned reliability measure equal to the weighted mean absolute difference between predicted confidence and observed frequency, where bins partition the range of predicted probabilities (10 equal-width bins in this work). For a multi-class target, ECE is computed by flattening (sample, class) pairs into (predicted_prob, was_correct) tuples.
- **Boundary conditions**: ECE underestimates miscalibration when bins contain few samples; the rare classes (warm-heavy 1.4%) contribute high variance to specific bins. The 10-bin choice is conventional but somewhat arbitrary.
- **Related concepts**: Reliability diagram, Brier score, isotonic regression.

## Isotonic calibration
- **Notation**: g_c : [0,1] → [0,1], a monotonic non-decreasing map per class c.
- **Definition**: A non-parametric post-hoc calibration method that fits a piecewise-constant monotonic function from raw classifier probabilities to calibrated probabilities, by minimizing weighted squared error between mapped probabilities and one-hot labels on a held-out calibration set. In multi-class settings, applied one-vs-rest per class with subsequent renormalization. Implemented via scikit-learn's CalibratedClassifierCV with method="isotonic".
- **Boundary conditions**: Requires sufficient calibration data per class (≥5 per fold); rare classes degrade if calibration sample size is too small. Cannot recover from rank errors in the base classifier.
- **Related concepts**: Platt scaling, expected calibration error, Brier score.

## Functional gradient descent (gradient boosting)
- **Notation**: f_k^{(m)}(x) = f_k^{(m-1)}(x) + η · tree_k^{(m)}(x), where ∂L/∂f_k = p_k - y_k and tree_k^{(m)} is fit to approximate -∂L/∂f_k.
- **Definition**: An optimization framework that minimizes a loss L(y, f) over predictions f by iteratively fitting a regression tree to the negative gradient of L w.r.t. f. For multinomial cross-entropy, the gradient is the (one-hot - softmax) residual, so each tree predicts a residual probability mass shift. The final model is f(x) = Σ_m η · tree^{(m)}(x), a sum of regression trees scaled by learning rate η.
- **Boundary conditions**: Trees are not differentiable in their split parameters; gradient boosting sidesteps this by descending in function space rather than parameter space. No backpropagation required: the ensemble depth-1 (sum of independents) means each tree's contribution is independent.
- **Related concepts**: HistGradientBoostingClassifier, LightGBM, XGBoost.

## Linear-pool blend
- **Notation**: P_blend(c) = w · P_ML(c) + (1-w) · P_NWS(c), w ∈ [0, 1].
- **Definition**: A scalar-weighted convex combination of two probabilistic forecasts over the same target. Properties: preserves probability simplex (sums to 1, non-negative); strictly proper-scoring-rule-compatible; cannot improve resolution beyond the better component but can reduce reliability by averaging biases.
- **Boundary conditions**: Single weight w shared across (sample, class) — no per-sample mixing. The pure-pool form is dominated in theory by logarithmic pooling for spectral information, but linear pool is more robust to extreme component probabilities.
- **Related concepts**: Logarithmic pool, ensemble forecasting, Brier decomposition.

## Histogram-based gradient boosting
- **Notation**: HistGBM with parameters (n_iter, max_depth, max_leaf_nodes, learning_rate, l2_regularization, min_samples_leaf).
- **Definition**: A gradient-boosting variant that bins continuous features into a fixed number of histogram bins (default 256 in scikit-learn) before split-finding, replacing O(n_samples) sorting with O(n_bins) histogram aggregation per node. Native support for missing values (NaN routes to the side that minimizes loss) and for declared categorical features (sorted by gradient stat per category). Implemented by scikit-learn's HistGradientBoostingClassifier and by LightGBM.
- **Boundary conditions**: Slight accuracy loss vs exact split-finding (typically ≤ 0.5%) in exchange for 5-50× speedup on large data. Histogram construction reduces effective resolution at fine quantiles, mostly irrelevant for our 25-feature setup.
- **Related concepts**: Functional gradient descent, LightGBM, NaN handling.
