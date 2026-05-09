# Remediation Plan: Markov Weather Forecasting Project

## Context

Personal-use research project at `D:\Projects\Markov_Weather_Forecasting\` with companion runtime scripts at `D:\Scripts\weather_*.py`. The pipeline forecasts daily 9-state weather regimes (3 temperature tiers × 3 precipitation tiers) for KCOS at 1/3/7-day horizons via gradient boosting + isotonic calibration + inference-time NWS blending.

The project was built rapidly without applying the user's standard coding standards (CLAUDE.md Rules 3-4: SOLID/SOFA, lint 10/10). User has explicitly **scoped out** tests, security audit, and full SOLID class restructure (this is personal-use, not distributed). Remaining cleanup focuses on lint, function decomposition, deduplication of training-script logic into a small package, hygiene fixes, and a project README.

A 14-page LaTeX paper and a complete ARA artifact already exist at `D:\Projects\Markov_Weather_Forecasting\paper.pdf` and `D:\Projects\Markov_Weather_Forecasting\ara\`. The ARA stubs at `ara\src\execution\` are essentially the cleaned-up reference for what the production code *should* look like — they can guide the package extraction.

## Files in scope

Eight runtime scripts (`D:\Scripts\`):

| File | Lines | Notes |
|------|------:|-------|
| `weather_markov_forecast.py` | 471 | Markov baseline + ACIS fetch + state classifier (all in one) |
| `weather_regime_ml.py` | 522 | ML training: build_features (99 lines), main (204 lines) |
| `weather_regime_ml_tune.py` | 269 | RandomizedSearchCV variant; ~80% duplication of weather_regime_ml.py main |
| `weather_regime_ml_lgbm.py` | 227 | LightGBM variant; same duplication pattern |
| `weather_regime_ml_production.py` | 144 | Production retrain; same |
| `weather_forecast_now.py` | 299 | Live forecast; main 142 lines |
| `weather_forecast_blend.py` | 341 | NWS blend backtest; multiple long fns |
| `weather_markov_nws_oneshot.py` | 316 | Single-instance Markov-vs-NWS comparison |

Plus `D:\Projects\Markov_Weather_Forecasting\code\generate_figures.py` (~280 lines).

Reference (do NOT edit; these are the ARA spec): `D:\Projects\Markov_Weather_Forecasting\ara\src\execution\{state_classifier,markov_chain,regime_classifier,nws_blend}.py`.

## Critical constants and behavior to preserve

- **State encoding**: `s = 3 * temp_tier + precip_tier`, where temp_tier uses DOY-relative terciles with `DOY_WINDOW = 31`, precip_tier thresholds `PRECIP_DRY_MAX = 0.005` and `PRECIP_LIGHT_MAX = 0.10`.
- **Markov**: `LAPLACE_ALPHA = 0.5`.
- **ACIS**: `STATION = "KCOS"`, `START_DATE = "1948-04-01"`, `END_DATE = "2026-05-08"`. Cache files in `D:\Scripts\weather_data\{kcos,kpub,kden,kapa}_daily_acis.json`.
- **Neighbor stations**: `["KPUB", "KDEN", "KAPA"]`.
- **GBM hyperparameters (tuned)**: `learning_rate=0.0156, max_depth=3, max_leaf_nodes=15, l2_regularization=10.0, min_samples_leaf=10, max_iter=600, early_stopping=True, validation_fraction=0.15, n_iter_no_change=10, random_state=42`.
- **Categorical feature indices**: `[0, 1, 2, 15, 16, 19, 22]` (state lags + month + neighbor states).
- **Train/Val/Test (test-evaluated artifact)**: `1948-04-01..2020-12-31 / 2021-01-01..2022-12-31 / 2023-01-01..2025-12-31`.
- **Train/Cal (production artifact)**: `1948-04-01..2023-12-31 / 2024-01-01..2026-04-30`. Note: `cv=5` requires the larger calibration window (a 120-day window fails because `warm-heavy` has too few samples for 5-fold CV).
- **NWS soft-conversion constants**: `TEMP_MASS_TARGET=0.80, TEMP_MASS_ADJACENT=0.15, TEMP_MASS_FAR=0.05`; `p_heavy_given_wet=0.396` (climatological).
- **Calibration via `FrozenEstimator + CalibratedClassifierCV(method="isotonic", cv=5)`** (sklearn 1.6+ idiom; `cv='prefit'` was deprecated).

## Don't-break list

1. **`weather_forecast_now.py` should still produce live forecasts using `regime_classifiers_production.pkl`.** The script auto-prefers production artifact, falls back to test-evaluated `regime_classifiers.pkl`. Both pickles must remain loadable after refactor.
2. **Pickle backward compatibility**: Existing `regime_classifiers*.pkl` files were saved with the current dict schema (`{models, feature_indices, feature_names, horizons, trained_through, calibration_window, test_window, doy_clim_temp, terciles, neighbor_stations, neighbor_terciles, ...}`). The refactor MUST preserve this dict schema on save and on load. If a class-based artifact is added, save it under a separate filename (e.g., `regime_classifiers_v2.pkl`).
3. **CLI invocation patterns** stay identical: `cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_*.py` (no new required args).
4. **ACIS cache filenames** (`kcos_daily_acis.json`, etc.) and JSON schema (`{station, start, end, data: [{date, maxt, mint, pcpn}, ...]}`) are stable — re-fetching is expensive (network).
5. **Existing `D:\Documents\Claude_References\Weather_Data_Reference.md`** registers all script paths; keep current paths working (the scripts in `D:\Scripts\` should remain the user-facing entry points).

## Plan

Follow this order; each step's output gates the next.

### Step 1 — Lint baseline (~30 min)

1. Create `D:\Scripts\pyproject.toml` with the following pylint config block:
   - `[tool.pylint.basic]`: `good-names = ["M", "w", "h", "p", "t", "x", "y", "X", "n", "k", "c", "d", "i", "j", "_"]`
   - `[tool.pylint.format]`: `max-line-length = 110`
   - `[tool.pylint.design]`: `max-locals = 25`, `max-args = 8`, `max-statements = 80`, `max-branches = 15`
   - `[tool.pylint."messages control"]`: disable `invalid-name` for math-style locals, `missing-function-docstring` (we'll add selectively), `too-many-locals` (relax for scientific main()s — but bounded by max-locals=25)
2. Run `pylint weather_*.py` from `D:\Scripts\` and capture baseline scores per file. Save output to `D:\Scripts\.pylint-baseline.txt` for reference.
3. **Do not fix issues yet** — just establish the baseline. Issues will be addressed in step 4 after refactoring (otherwise we'd lint, refactor, lint again — wasted effort).

### Step 2 — Package extraction (`weather_regime_pkg/`) (~2-3 hr)

Create `D:\Scripts\weather_regime_pkg\` as a proper Python package. Modules and responsibilities:

- `__init__.py` — re-export the top-level names users import
- `_io.py` — `setup_utf8_stdout()` (the `sys.stdout.reconfigure` boilerplate currently duplicated in 5+ scripts)
- `acis.py` — `fetch_acis(station_id, start_date, end_date)` with per-station JSON caching; `_parse_temp`, `_parse_pcpn` helpers (private)
- `state_classifier.py` — `DailyRecord` dataclass; `doy(date_str)`; `avg_temp(rec)`; `build_doy_terciles(train_rows, window)`; `precip_tier(p)`; `temp_tier(avg_t, thresholds)`; `classify(rows, terciles)`
- `markov.py` — `fit_transitions(train_rows, alpha)`; `stationary_distribution(M)`; `mixing_time(M, epsilon)`; `total_variation_decay(M, horizons)`; `predict_h_step(M, current_state, h)`; `fit_climatology(train_rows, window)`
- `features.py` — `doy_climatology_temp(train_rows)`; `build_features(rows, doy_clim_temp, neighbors)`; `targets_for_horizon(rows, valid_idx, h)`; `split_by_date(rows, valid_idx, train_end, val_start, val_end, test_start, test_end)`
- `metrics.py` — `multiclass_brier(probs, y_true, n_classes)`; `expected_calibration_error(probs, y_true, n_bins)`; `reliability_data(probs, y_true, n_bins)`; `topk_correct(probs, y_true)`
- `nws.py` — `fetch_latest_nws_snapshot(con, as_of_date)`; `nws_to_probs(forecast_tmax, forecast_tmin, forecast_pop, target_date, terciles, p_heavy_given_wet)`; `pop_to_tier(max_pop)`; `estimate_p_heavy_given_wet(rows)`; `blend(p_ml, p_nws, w)`; `search_best_w(samples, grid)`
- `trainer.py` — central `RegimeForecastTrainer` class with `TrainerConfig` dataclass.

`TrainerConfig` fields (dataclass, frozen):
```python
@dataclass(frozen=True)
class TrainerConfig:
    horizons: tuple[int, ...] = (1, 3, 7)
    n_states: int = 9
    train_end: str = "2020-12-31"
    val_start: str = "2021-01-01"
    val_end: str = "2022-12-31"
    test_start: str | None = "2023-01-01"   # None for production
    test_end: str | None = "2025-12-31"
    neighbor_stations: tuple[str, ...] = ("KPUB", "KDEN", "KAPA")
    classifier_kind: str = "histgbm"        # "histgbm" | "lgbm" | "histgbm_tuned"
    use_random_search: bool = False
    n_search_trials: int = 30
    n_search_folds: int = 5
    artifact_path: Path = Path("D:/Scripts/weather_data/regime_classifiers.pkl")
    reliability_path: Path = Path("D:/Scripts/weather_data/regime_reliability.png")
```

`RegimeForecastTrainer` methods:
- `__init__(self, config: TrainerConfig)`
- `load_data() -> tuple[rows, neighbor_lookups, terciles, neighbor_terciles, doy_clim_temp]`
- `build_dataset() -> tuple[X, valid_idx, cat_indices, feature_names, masks_per_split]`
- `fit_classifiers() -> dict[h, base_classifier]` — dispatches on `config.classifier_kind`; for `histgbm_tuned` runs RandomizedSearchCV
- `calibrate(base_models, X_val, y_val_per_h) -> dict[h, CalibratedClassifierCV]`
- `evaluate(models, X_test, y_test_per_h) -> dict[h, metrics_dict]` (skipped if `test_start is None`)
- `save_artifact(models, ...)` — writes the dict schema preserved from the original
- `plot_reliability(models_per_h, X_test, y_test) -> matplotlib Figure` (saved to `config.reliability_path`)
- `run() -> dict` — orchestrates the above; returns metrics dict (empty for production)

Subclassing for LGBM is unnecessary — `fit_classifiers()` dispatches via `config.classifier_kind`. This avoids ceremony.

The classifier-construction helper:
```python
def _make_base_classifier(self, kind: str, cat_indices: list[int]):
    if kind == "histgbm":
        return HistGradientBoostingClassifier(
            categorical_features=cat_indices, **HGB_PARAMS_DEFAULT)
    if kind == "histgbm_tuned":
        return HistGradientBoostingClassifier(
            categorical_features=cat_indices, **HGB_PARAMS_TUNED)
    if kind == "lgbm":
        return lgb.LGBMClassifier(**LGBM_PARAMS, random_state=42, n_jobs=-1)
    raise ValueError(f"unknown classifier_kind={kind!r}")
```

After the package exists, rewrite the four trainer scripts as thin shims (target ≤50 lines each):

- `weather_regime_ml.py`:
  ```python
  from weather_regime_pkg import RegimeForecastTrainer, TrainerConfig
  if __name__ == "__main__":
      RegimeForecastTrainer(TrainerConfig(classifier_kind="histgbm")).run()
  ```
- `weather_regime_ml_tune.py`: same with `classifier_kind="histgbm_tuned", use_random_search=True`
- `weather_regime_ml_lgbm.py`: `classifier_kind="lgbm"`, artifact_path overridden
- `weather_regime_ml_production.py`: production split (`train_end="2023-12-31"`, `val_start="2024-01-01"`, `val_end="2026-04-30"`, `test_start=None`)

### Step 3 — Decompose remaining `main()`s (~1-2 hr)

Files NOT in the trainer family but with overlong `main()`s:

- `weather_forecast_now.py` (`main()` is 142 lines): split into
  - `load_artifact(path) -> dict`
  - `find_anchor_state(rows) -> tuple[int, dict]` (returns t_idx and the row)
  - `predict_horizons(art, X, horizons) -> dict[h, ndarray]`
  - `build_target_dates(t_date, horizons) -> dict[h, str]`
  - `format_ml_forecast_block(predictions, target_dates, art) -> str`
  - `format_nws_forecast_block(nws_by_date, terciles, today) -> str`
  - `format_comparison_block(predictions, target_dates, nws_by_date, terciles) -> str`
  - `main()` becomes <30 lines orchestrating these.
- `weather_markov_nws_oneshot.py` (`main()` 145 lines): same pattern (`fetch_data`, `compute_predictions`, `print_per_target`, `print_scorecard`, `print_probabilistic_summary`, `main()`).
- `weather_forecast_blend.py` (`main()` ~100 lines): split into `walk_eval_window(...)`, `score_horizon(samples, h)`, `print_horizon_table(...)`, `print_summary(...)`, `main()`.
- `generate_figures.py`: already has per-figure functions; `main()` is short. Skip unless lint flags it.

After Step 2 most of `weather_markov_forecast.py`'s helpers are now in the package; that script's `main()` (currently 134 lines) becomes a Markov-only diagnostic (transition matrix print, mixing-time analysis). Move the standalone `main()` into a new `weather_markov_diagnostic.py` (or keep weather_markov_forecast.py with its `main()` reduced to ~30 lines that calls `weather_regime_pkg.markov` helpers and prints a summary).

### Step 4 — Lint to 10/10 + type hints (~1-2 hr)

1. Re-run `pylint weather_regime_pkg/ weather_*.py` from `D:\Scripts\`.
2. Fix issues iteratively. Expected categories:
   - `import-order` (group: stdlib / third-party / local)
   - `unused-import` (after package extraction many top-of-file imports become stale)
   - `line-too-long` (cap at 110)
   - `too-many-arguments` (force into dataclass groups; we already have `TrainerConfig`)
   - `missing-module-docstring` (add 2-3 line module docstring everywhere)
3. Add type hints throughout. The ARA stubs at `D:\Projects\Markov_Weather_Forecasting\ara\src\execution\` are good reference — they have proper hints already.
4. Run `mypy weather_regime_pkg/` (no need for full repo mypy unless time permits).
5. Goal: each file ≥9.5/10 pylint score, 10/10 preferred. Some scientific-code patterns (numpy assignments, matplotlib calls) trip pylint with false positives; selectively `# pylint: disable=` with a documented reason or just accept ≥9.5.

### Step 5 — Hygiene (~30-45 min)

1. Replace 5+ instances of `try: sys.stdout.reconfigure(...) except (AttributeError, ValueError): pass` with `from weather_regime_pkg._io import setup_utf8_stdout; setup_utf8_stdout()`.
2. Remove all `sys.path.insert(0, str(Path(__file__).parent))` hacks — once `weather_regime_pkg` is on sys.path (either install via `pip install -e D:\Scripts\` or just rely on cwd-on-path), these are no longer needed.
3. Sweep for inline magic numbers: `0.0001`, `0.005`, `0.10`, `31`, `0.5`, `0.396`, `0.80`, `0.15`, `0.05`. Most are at the top of their file as named constants — confirm none escaped into function bodies.
4. Decide whether to install `weather_regime_pkg` via `pip install -e D:\Scripts\`. Recommendation: yes, it makes the package import-clean from anywhere. Add `D:\Scripts\setup.cfg` (minimal) or pyproject `[project]` block.

### Step 6 — README + selective docstrings (~30 min)

1. Write `D:\Projects\Markov_Weather_Forecasting\README.md`:
   - One-paragraph project summary (point at paper.pdf for details).
   - Quickstart: how to run live forecast, how to retrain.
   - Artifact glossary: which `regime_classifiers_*.pkl` is which.
   - Pipeline diagram or reference to `figures/fig_pipeline.pdf`.
   - Pointer to ARA at `ara/PAPER.md` for structured knowledge.
2. Add or upgrade module-level docstrings (one short paragraph per `.py` describing purpose + usage).
3. Per-function docstrings: only for non-obvious public functions in `weather_regime_pkg/`. Skip for self-evident helpers.

## Verification (per step)

| Step | Smoke test |
|------|-----------|
| 1 | `pylint --version` runs; baseline file written to `D:\Scripts\.pylint-baseline.txt` |
| 2 | `python -c "from weather_regime_pkg import RegimeForecastTrainer, TrainerConfig"` succeeds; `weather_regime_ml.py` runs end-to-end producing the same metrics as before (compare `regime_classifiers.pkl` test metrics within ±0.005 Brier — same hyperparameters, same data, same results expected). |
| 3 | `weather_forecast_now.py` runs and prints the same live forecast format as the current version. |
| 4 | `pylint weather_regime_pkg/` reports ≥9.5/10. `mypy weather_regime_pkg/` reports zero errors. |
| 5 | `grep -r "sys.stdout.reconfigure" D:\Scripts\weather_*.py` returns no hits. `grep -r "sys.path.insert" D:\Scripts\weather_*.py` returns no hits. |
| 6 | README.md exists; `markdownlint` (or visual review) clean. |

End-to-end smoke test after all steps:
```bash
cd /mnt/d/Scripts
/mnt/d/Python313/python.exe weather_regime_ml.py        # retrain test-evaluated artifact
/mnt/d/Python313/python.exe weather_regime_ml_production.py  # retrain production artifact
/mnt/d/Python313/python.exe weather_forecast_now.py     # live forecast
/mnt/d/Python313/python.exe weather_forecast_blend.py   # blend backtest
```
All four should produce output matching the baseline (which is captured in `D:\Documents\Claude_References\Session_Logs\session_2026_05_09.md`).

## Pickle compatibility note

Existing pickles (`regime_classifiers*.pkl`) save the dict schema:
```
{
  "models": {h: CalibratedClassifierCV},
  "feature_indices": [0, 1, 2, 15, 16, 19, 22],
  "feature_names": [...],
  "horizons": [1, 3, 7],
  "trained_through": "...",
  "calibration_window": ("...", "..."),
  "test_window": ("...", "...") or None,
  "doy_clim_temp": np.ndarray,
  "terciles": dict[int, tuple],
  "neighbor_stations": [...],
  "neighbor_terciles": dict[str, dict[int, tuple]],
  ...
}
```

The refactor MUST keep this exact schema on save (and on load via `weather_forecast_now.py`). If `RegimeForecastTrainer.save_artifact()` adds new fields, that's fine; just don't remove existing ones. After Step 2, retrain both `regime_classifiers.pkl` and `regime_classifiers_production.pkl` to make sure the new code can save and the existing scripts can still load.

## Out of scope (per user)

- Tests (no pytest, no BDD scenarios, no coverage targets)
- Mutation testing
- Security audit (`bandit`)
- Multi-station generalization (training a separate KPUB or KDEN model)
- Containerization or live-deployment infra
- Hyperparameter re-tuning (current tuned values are kept)

## Files that get touched

Edited (in `D:\Scripts\`):
- `weather_markov_forecast.py` — slimmed; helpers move to package
- `weather_regime_ml.py`, `_tune.py`, `_lgbm.py`, `_production.py` — become thin shims
- `weather_forecast_now.py` — main() decomposed; uses package classifier loaders
- `weather_forecast_blend.py` — main() decomposed; uses package
- `weather_markov_nws_oneshot.py` — main() decomposed; uses package

Created (in `D:\Scripts\`):
- `pyproject.toml` (lint config; later possibly `[project]` for `pip install -e`)
- `setup.cfg` (if needed for editable install)
- `weather_regime_pkg/__init__.py`
- `weather_regime_pkg/_io.py`
- `weather_regime_pkg/acis.py`
- `weather_regime_pkg/state_classifier.py`
- `weather_regime_pkg/markov.py`
- `weather_regime_pkg/features.py`
- `weather_regime_pkg/metrics.py`
- `weather_regime_pkg/nws.py`
- `weather_regime_pkg/trainer.py`
- `.pylint-baseline.txt`

Created (in `D:\Projects\Markov_Weather_Forecasting\`):
- `README.md`

Untouched:
- `paper.tex`, `paper.pdf`
- `ara/` (entire artifact)
- `code/generate_figures.py` (only touched if pylint flags it in step 4)
- All cached `*_daily_acis.json` files
- Existing pickle files (kept until verified the new code can re-save them; then optionally retrained)

## Estimated total effort

~6-9 hours of actual work. Order-dependent: Step 2 (package) is the gating change; Steps 3-5 depend on it being clean.
