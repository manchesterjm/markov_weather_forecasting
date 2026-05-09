"""Hyperparameter sweep (RandomizedSearchCV + TimeSeriesSplit) for the regime
ML forecaster, then refit + calibrate the best params per horizon.

Saves regime_classifiers.pkl with `tuned_params` extra metadata.

Run:
    cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_regime_ml_tune.py
"""

from __future__ import annotations

from weather_regime_pkg import RegimeForecastTrainer, TrainerConfig, setup_utf8_stdout


def main() -> None:
    setup_utf8_stdout()
    cfg = TrainerConfig(
        classifier_kind="histgbm_tuned",
        use_random_search=True,
        n_search_trials=30,
        n_search_folds=5,
    )
    RegimeForecastTrainer(cfg).run()


if __name__ == "__main__":
    main()
