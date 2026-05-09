# Training Configuration

## learning_rate
- **Value**: 0.0156 (tuned)
- **Rationale**: A smaller-than-default learning rate paired with more iterations and stronger regularization yields slightly more conservative, smoother probability surfaces. Identified as the winner of a 30-trial RandomizedSearchCV at all three horizons.
- **Search range**: log-uniform [0.01, 0.15]
- **Sensitivity**: medium. ±0.005 shifts test Brier by ~0.005 at h=1.
- **Source**: §5.3 of paper; `weather_regime_ml_tune.py` PARAM_DIST.

## max_depth
- **Value**: 3 (tuned)
- **Rationale**: Shallower trees with more iterations approximate a more conservative averaging behavior. Tuned configuration prefers depth 3 over the default of 6.
- **Search range**: {3, 4, 5, 6, 7, 8, 10, None}
- **Sensitivity**: low at this regularization level. Depths 3 and 5 yield comparable test metrics.
- **Source**: §5.3 of paper.

## max_leaf_nodes
- **Value**: 15 (tuned)
- **Rationale**: Constrains effective tree complexity; pairs with max_depth=3 (max possible leaves at depth 3 is 8, so this is somewhat decorative but caps any wider-than-balanced tree).
- **Search range**: {15, 31, 63, 127, 255}
- **Sensitivity**: low.
- **Source**: §5.3 of paper.

## l2_regularization
- **Value**: 10.0 (tuned)
- **Rationale**: Higher regularization than scikit-learn's default (1.0), counteracting any tendency to overfit on rare-state pairs in the long training history.
- **Search range**: {0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0}
- **Sensitivity**: medium. Setting l2=0 produces noticeably more variable test Brier across runs.
- **Source**: §5.3 of paper.

## min_samples_leaf
- **Value**: 10 (tuned)
- **Rationale**: Permits fine-grained leaf splits; coarser settings (≥ 50) would erase distinctions in rare states.
- **Search range**: {10, 20, 30, 50, 100, 200}
- **Sensitivity**: low.
- **Source**: §5.3 of paper.

## max_iter
- **Value**: 600 (with early stopping)
- **Rationale**: Generous upper bound; early stopping on internal 15% validation typically halts training around iteration 100-300 depending on horizon.
- **Search range**: {200, 400, 600}
- **Sensitivity**: low (early stopping renders this a soft cap).
- **Source**: §5.3 of paper.

## early_stopping
- **Value**: True
- **Rationale**: Internal validation loss-monitoring prevents overfitting and finds a natural iteration count automatically.
- **Search range**: not searched.
- **Sensitivity**: high if disabled with high max_iter.
- **Source**: scikit-learn default.

## validation_fraction
- **Value**: 0.15
- **Rationale**: Fraction of training data held out as internal validation for early stopping. 0.15 = ~4,000 samples on the 26,500-sample training set, sufficient for stable validation loss estimates.
- **Search range**: not searched.
- **Sensitivity**: low between 0.1 and 0.2.
- **Source**: scikit-learn default.

## n_iter_no_change
- **Value**: 10
- **Rationale**: Number of consecutive iterations of no validation-loss improvement before halting. 10 is a reasonable conservative default.
- **Search range**: not searched.
- **Sensitivity**: medium. Smaller values (e.g., 5) stop training too early; larger values (e.g., 20) risk overfitting.
- **Source**: scikit-learn default.

## random_state
- **Value**: 42
- **Rationale**: Standard convention for reproducibility. Note: the same seed used by RandomizedSearchCV results in identical candidate sampling across horizons — explaining why the same hyperparameters won at all three.
- **Search range**: not searched.
- **Sensitivity**: low (model converges to similar configuration regardless of seed for tabular gradient boosting).
- **Source**: scikit-learn convention.

## categorical_features
- **Value**: [0, 1, 2, 15, 16, 19, 22]
- **Rationale**: Indices of (KCOS state lags 0-2, month, KPUB state, KDEN state, KAPA state). HistGradientBoostingClassifier handles categoricals natively via gradient-statistic sorting.
- **Search range**: not searched.
- **Sensitivity**: medium if mis-set. Treating these as continuous would lose information.
- **Source**: §5.2 of paper.

## n_trials (hyperparameter search)
- **Value**: 30
- **Rationale**: Reasonable trade-off between exploration of the 6-D grid and wall time. With n_jobs=-1 on a single workstation, 30 trials × 5 folds × 3 horizons completes in ~67 seconds total.
- **Search range**: not searched.
- **Sensitivity**: medium. 100 trials might find marginally better configurations.
- **Source**: §5.3 of paper.

## n_folds (TimeSeriesSplit)
- **Value**: 5
- **Rationale**: Expanding-window CV with 5 folds gives reasonable signal on 26,500 training samples without exorbitant runtime.
- **Search range**: not searched.
- **Sensitivity**: low.
- **Source**: §5.3 of paper.

## scoring (RandomizedSearchCV)
- **Value**: neg_log_loss
- **Rationale**: Proper scoring rule on probability vectors; aligns with downstream Brier evaluation.
- **Search range**: not searched (alternative: brier_score_loss).
- **Sensitivity**: low — both proper rules tend to identify similar optima.
- **Source**: §5.3 of paper.
