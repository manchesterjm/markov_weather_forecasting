"""Central RegimeForecastTrainer with TrainerConfig dataclass.

Encapsulates the per-horizon HistGBM (or LightGBM) fit + isotonic calibration
that all four trainer scripts (weather_regime_ml, _tune, _lgbm, _production)
share. `classifier_kind` dispatches between the variants.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from .acis import fetch_acis
from .features import (build_features, doy_climatology_temp, split_by_date,
                       targets_for_horizon)
from .markov import N_STATES, fit_climatology, fit_transitions
from .metrics import (baseline_predictions, expected_calibration_error,
                      multiclass_brier, reliability_data)
from .state_classifier import build_doy_terciles, classify

OUT_DIR = Path(__file__).resolve().parent.parent / "weather_data"

HGB_PARAMS_DEFAULT: dict = {
    "max_depth": 6,
    "max_iter": 300,
    "learning_rate": 0.05,
    "l2_regularization": 1.0,
    "random_state": 42,
    "early_stopping": True,
    "validation_fraction": 0.15,
}

HGB_PARAMS_TUNED: dict = {
    "learning_rate": 0.0156,
    "max_depth": 3,
    "max_leaf_nodes": 15,
    "l2_regularization": 10.0,
    "min_samples_leaf": 10,
    "max_iter": 600,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "n_iter_no_change": 10,
    "random_state": 42,
}

LGBM_PARAMS: dict = {
    "objective": "multiclass",
    "num_class": N_STATES,
    "learning_rate": 0.0156,
    "num_leaves": 15,
    "max_depth": 3,
    "min_child_samples": 10,
    "reg_lambda": 10.0,
    "n_estimators": 600,
    "n_jobs": -1,
    "verbose": -1,
}

PARAM_DIST: dict = {
    "max_depth":         [3, 4, 5, 6, 7, 8, 10, None],
    "learning_rate":     stats.loguniform(0.01, 0.15),
    "l2_regularization": [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    "min_samples_leaf":  [10, 20, 30, 50, 100, 200],
    "max_leaf_nodes":    [15, 31, 63, 127, 255],
    "max_iter":          [200, 400, 600],
}


@dataclass(frozen=True)
class TrainerConfig:
    """Frozen config for RegimeForecastTrainer.

    Set test_start=None and test_end=None to skip the held-out test split
    (production-mode retrain). Override classifier_kind to dispatch to the
    LightGBM or tuned-hyperparameter variants.
    """

    horizons: tuple[int, ...] = (1, 3, 7)
    n_states: int = N_STATES
    train_end: str = "2020-12-31"
    val_start: str = "2021-01-01"
    val_end: str = "2022-12-31"
    test_start: Optional[str] = "2023-01-01"
    test_end: Optional[str] = "2025-12-31"
    neighbor_stations: tuple[str, ...] = ("KPUB", "KDEN", "KAPA")
    classifier_kind: str = "histgbm"
    use_random_search: bool = False
    n_search_trials: int = 30
    n_search_folds: int = 5
    random_seed: int = 42
    artifact_path: Path = OUT_DIR / "regime_classifiers.pkl"
    reliability_path: Path = OUT_DIR / "regime_reliability.png"
    extra_artifact_fields: dict = field(default_factory=dict)


class RegimeForecastTrainer:  # pylint: disable=too-many-instance-attributes
    """End-to-end trainer for the per-horizon calibrated regime classifier.

    Holds intermediate state (rows, terciles, feature matrix, splits, fitted
    Markov + climatology baselines) across the load_data -> build_dataset ->
    fit_one_horizon -> evaluate -> save_artifact pipeline so each step can be
    inspected or replaced individually by a caller.
    """

    def __init__(self, config: TrainerConfig):
        self.config = config
        self.rows: list[dict] = []
        self.terciles: dict = {}
        self.doy_clim_temp: np.ndarray = np.zeros(0)
        self.neighbor_lookups: dict[str, dict] = {}
        self.neighbor_terciles: dict[str, dict] = {}
        self.X: np.ndarray = np.zeros((0, 0))
        self.valid_idx: np.ndarray = np.zeros(0, dtype=int)
        self.cat_indices: list[int] = []
        self.feature_names: list[str] = []
        self.train_m: np.ndarray = np.zeros(0, dtype=bool)
        self.val_m: np.ndarray = np.zeros(0, dtype=bool)
        self.test_m: np.ndarray = np.zeros(0, dtype=bool)
        self.M: Optional[np.ndarray] = None
        self.clim: Optional[np.ndarray] = None
        self.tuned_params_per_h: dict[int, dict] = {}

    # -- Data loading --------------------------------------------------

    def load_data(self) -> None:
        cfg = self.config
        print("Loading ACIS daily data ...")
        self.rows = fetch_acis("KCOS")
        train_for_terciles = [r for r in self.rows if r["date"] <= cfg.train_end]
        self.terciles = build_doy_terciles(train_for_terciles)
        classify(self.rows, self.terciles)
        self.doy_clim_temp = doy_climatology_temp(train_for_terciles)

        for sid in cfg.neighbor_stations:
            print(f"Loading {sid} ...")
            n_rows = fetch_acis(sid)
            n_train = [r for r in n_rows if r["date"] <= cfg.train_end]
            n_terc = build_doy_terciles(n_train)
            classify(n_rows, n_terc)
            self.neighbor_lookups[sid] = {r["date"]: r for r in n_rows}
            self.neighbor_terciles[sid] = n_terc
            valid = sum(1 for r in n_rows if r["state"] is not None)
            print(f"  {sid}: {valid}/{len(n_rows)} classifiable days")

    # -- Feature matrix + splits --------------------------------------

    def build_dataset(self) -> None:
        cfg = self.config
        print("Building feature matrix ...")
        self.X, self.valid_idx, self.cat_indices, self.feature_names = build_features(
            self.rows, self.doy_clim_temp, neighbors=self.neighbor_lookups,
        )
        print(f"  {len(self.valid_idx)} samples, {self.X.shape[1]} features, "
              f"categorical at {self.cat_indices}")

        self.train_m, self.val_m, self.test_m = split_by_date(
            self.rows, self.valid_idx,
            cfg.train_end, cfg.val_start, cfg.val_end, cfg.test_start, cfg.test_end,
        )
        print(f"  Train: {self.train_m.sum()}, Val: {self.val_m.sum()}, "
              f"Test: {self.test_m.sum()}")

        train_for_chain = [r for r in self.rows if r["date"] <= cfg.train_end]
        M, _ = fit_transitions(train_for_chain)
        self.M = M
        self.clim = fit_climatology(train_for_chain)

    # -- Per-horizon fit + calibrate ----------------------------------

    def _make_base_classifier(self, kind: str):
        if kind == "histgbm":
            return HistGradientBoostingClassifier(
                categorical_features=self.cat_indices, **HGB_PARAMS_DEFAULT,
            )
        if kind == "histgbm_tuned":
            return HistGradientBoostingClassifier(
                categorical_features=self.cat_indices, **HGB_PARAMS_TUNED,
            )
        if kind == "lgbm":
            # pylint: disable=import-outside-toplevel
            import lightgbm as lgb
            return lgb.LGBMClassifier(random_state=42, **LGBM_PARAMS)
        raise ValueError(f"unknown classifier_kind={kind!r}")

    def _fit_with_search(self, X_train, y_train) -> tuple[Any, dict, float, float]:
        cfg = self.config
        base = HistGradientBoostingClassifier(
            random_state=cfg.random_seed,
            categorical_features=self.cat_indices,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
        )
        search = RandomizedSearchCV(
            estimator=base,
            param_distributions=PARAM_DIST,
            n_iter=cfg.n_search_trials,
            scoring="neg_log_loss",
            cv=TimeSeriesSplit(n_splits=cfg.n_search_folds),
            n_jobs=-1,
            verbose=1,
            random_state=cfg.random_seed,
            refit=True,
        )
        t0 = time.time()
        search.fit(X_train, y_train)
        elapsed = time.time() - t0
        return search.best_estimator_, search.best_params_, search.best_score_, elapsed

    def _fit_lgbm(self, clf, X_train, y_train, X_val, y_val):
        # pylint: disable=import-outside-toplevel
        import lightgbm as lgb
        clf.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            categorical_feature=self.cat_indices,
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
        )
        return clf

    def _expand_classes(self, probs: np.ndarray, classes: np.ndarray,  # noqa: PLR0917
                        n_test: int) -> np.ndarray:
        """sklearn drops absent classes from .classes_; expand back to N_STATES."""
        full = np.zeros((n_test, self.config.n_states))
        for k, c in enumerate(classes):
            full[:, int(c)] = probs[:, k]
        return full

    def fit_one_horizon(self, h: int) -> tuple[Any, dict]:
        """Fit base classifier + isotonic calibrator for horizon h.

        Returns (calibrated_classifier, per_horizon_metadata).
        """
        cfg = self.config
        y, mask = targets_for_horizon(self.rows, self.valid_idx, h)
        train_idx = self.train_m & mask
        val_idx = self.val_m & mask
        test_idx = self.test_m & mask

        X_train, y_train = self.X[train_idx], y[train_idx]
        X_val, y_val = self.X[val_idx], y[val_idx]

        meta: dict = {"train_n": int(train_idx.sum()),
                      "val_n": int(val_idx.sum()),
                      "test_n": int(test_idx.sum()),
                      "test_idx": test_idx, "y": y}

        if cfg.use_random_search:
            best, best_params, best_score, elapsed = self._fit_with_search(
                X_train, y_train,
            )
            base_clf = best
            self.tuned_params_per_h[h] = best_params
            meta["best_params"] = best_params
            meta["cv_score"] = best_score
            meta["search_seconds"] = elapsed
            print(f"  Search done in {elapsed:.0f}s. CV neg-log-loss: {best_score:.4f}")
            print(f"  Best params: {best_params}")
        else:
            base_clf = self._make_base_classifier(cfg.classifier_kind)
            if cfg.classifier_kind == "lgbm":
                base_clf = self._fit_lgbm(base_clf, X_train, y_train, X_val, y_val)
                meta["best_iteration"] = int(getattr(base_clf, "best_iteration_", 0) or 0)
            else:
                base_clf.fit(X_train, y_train)

        cal = CalibratedClassifierCV(FrozenEstimator(base_clf), method="isotonic", cv=5)
        cal.fit(X_val, y_val)
        meta["base"] = base_clf
        return cal, meta

    # -- Evaluation ----------------------------------------------------

    def evaluate(self, h: int, cal, meta: dict) -> dict:
        """Compute uncalibrated and calibrated metrics on the test set, plus
        the three baselines. Returns the per-horizon metric dict (empty if no
        test set is configured)."""
        cfg = self.config
        if cfg.test_start is None:
            return {}
        test_idx = meta["test_idx"]
        y = meta["y"]
        if test_idx.sum() == 0:
            return {}

        X_test, y_test = self.X[test_idx], y[test_idx]
        base_clf = meta["base"]

        probs_uncal = self._expand_classes(
            base_clf.predict_proba(X_test), base_clf.classes_, len(y_test),
        )
        probs_cal = self._expand_classes(
            cal.predict_proba(X_test), cal.classes_, len(y_test),
        )

        markov, persist, climp = baseline_predictions(
            self.rows, self.valid_idx, h, self.M, self.clim,
        )
        baselines: dict[str, dict] = {}
        for name, p in (("Markov", markov[test_idx]),
                        ("Persistence", persist[test_idx]),
                        ("Climatology", climp[test_idx])):
            baselines[name] = {
                "acc": float(np.mean(np.argmax(p, axis=1) == y_test)),
                "brier": multiclass_brier(p, y_test),
                "logloss": log_loss(y_test, np.clip(p, 1e-9, 1.0),
                                    labels=list(range(self.config.n_states))),
                "ece": expected_calibration_error(p, y_test),
            }

        return {
            "ml_uncal": self._scores(probs_uncal, y_test),
            "ml_cal": self._scores(probs_cal, y_test),
            **baselines,
            "_probs_cal": probs_cal,
            "_probs_uncal": probs_uncal,
            "_markov_t": markov[test_idx],
            "_y_test": y_test,
        }

    def _scores(self, probs: np.ndarray, y_test: np.ndarray) -> dict:
        return {
            "acc": float(np.mean(np.argmax(probs, axis=1) == y_test)),
            "brier": multiclass_brier(probs, y_test),
            "logloss": log_loss(y_test, np.clip(probs, 1e-9, 1.0),
                                labels=list(range(self.config.n_states))),
            "ece": expected_calibration_error(probs, y_test),
        }

    # -- Plotting + saving --------------------------------------------

    def plot_reliability(self, results: dict[int, dict]) -> None:
        cfg = self.config
        if cfg.test_start is None or not results:
            return
        # pylint: disable=import-outside-toplevel
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: E402
        fig, axes = plt.subplots(1, len(cfg.horizons), figsize=(5 * len(cfg.horizons), 5),
                                 sharey=True)
        if len(cfg.horizons) == 1:
            axes = [axes]
        for ax, h in zip(axes, cfg.horizons):
            r = results.get(h, {})
            if not r:
                continue
            y_test = r["_y_test"]
            ece_cal = r["ml_cal"]["ece"]
            ece_uncal = r["ml_uncal"]["ece"]
            bx, by, bn = reliability_data(r["_probs_cal"], y_test, n_bins=10)
            bx_u, by_u, bn_u = reliability_data(r["_probs_uncal"], y_test, n_bins=10)
            bx_m, by_m, bn_m = reliability_data(r["_markov_t"], y_test, n_bins=10)
            ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="ideal")
            ax.plot(bx[bn > 0], by[bn > 0], "o-", color="C0",
                    label=f"ML cal (ECE={ece_cal:.3f})")
            ax.plot(bx_u[bn_u > 0], by_u[bn_u > 0], "x--", color="C1",
                    label=f"ML uncal (ECE={ece_uncal:.3f})")
            ax.plot(bx_m[bn_m > 0], by_m[bn_m > 0], "s:", color="C2",
                    label=f"Markov (ECE={r['Markov']['ece']:.3f})")
            ax.set_xlabel("Predicted probability")
            if h == cfg.horizons[0]:
                ax.set_ylabel("Observed frequency")
            ax.set_title(f"h = {h} day{'s' if h > 1 else ''}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.legend(fontsize=8, loc="upper left")
            ax.grid(alpha=0.3)
        fig.suptitle("Reliability diagrams: KCOS regime forecast", fontsize=12)
        fig.tight_layout()
        fig.savefig(cfg.reliability_path, dpi=120)
        print(f"\nReliability diagram saved: {cfg.reliability_path}")

    def save_artifact(self, models: dict[int, Any]) -> None:
        cfg = self.config
        artifact = {
            "models": models,
            "feature_indices": self.cat_indices,
            "feature_names": self.feature_names,
            "horizons": list(cfg.horizons),
            "trained_through": cfg.train_end,
            "calibration_window": (cfg.val_start, cfg.val_end),
            "test_window": ((cfg.test_start, cfg.test_end)
                            if cfg.test_start else None),
            "doy_clim_temp": self.doy_clim_temp,
            "terciles": self.terciles,
            "neighbor_stations": list(cfg.neighbor_stations),
            "neighbor_terciles": self.neighbor_terciles,
        }
        if self.tuned_params_per_h:
            artifact["tuned_params"] = self.tuned_params_per_h
            artifact["n_trials"] = cfg.n_search_trials
            artifact["n_folds"] = cfg.n_search_folds
        artifact.update(cfg.extra_artifact_fields)
        cfg.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cfg.artifact_path, "wb") as f:
            pickle.dump(artifact, f)
        print(f"Model artifact saved: {cfg.artifact_path}")

    # -- Orchestrator --------------------------------------------------

    def run(self) -> dict[int, dict]:
        cfg = self.config
        self.load_data()
        self.build_dataset()

        results: dict[int, dict] = {}
        models: dict[int, Any] = {}
        for h in cfg.horizons:
            print(f"\n--- horizon h={h} ---")
            cal, meta = self.fit_one_horizon(h)
            models[h] = cal
            r = self.evaluate(h, cal, meta)
            if r:
                results[h] = r

        self.plot_reliability(results)
        self.save_artifact(models)

        if results:
            self._print_summary(results)
        return results

    def _print_summary(self, results: dict[int, dict]) -> None:
        cfg = self.config
        print("\n" + "=" * 84)
        print("TEST SET METRICS")
        print("=" * 84)
        hdr = f"{'Horizon':>7} {'Model':<14} {'Top-1':>8} {'Brier':>8} {'LogLoss':>9} {'ECE':>7}"
        print(hdr)
        print("-" * 84)
        for h in cfg.horizons:
            r = results.get(h)
            if not r:
                continue
            for name in ("ml_cal", "ml_uncal", "Markov", "Persistence", "Climatology"):
                m = r[name]
                label = {"ml_cal": "ML calibrated", "ml_uncal": "ML uncal."}.get(name, name)
                print(f"{h:>7d} {label:<14} {100*m['acc']:>7.1f}% "
                      f"{m['brier']:>8.4f} {m['logloss']:>9.4f} {m['ece']:>7.4f}")
            print()
