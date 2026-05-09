"""Production retrain (no held-out test set; calibrate on most recent ~2 yrs).

Train: 1948-04-01 .. 2023-12-31; calibration: 2024-01-01 .. 2026-04-30.
Generalization estimate comes from the test-evaluated artifact.

Saves regime_classifiers_production.pkl using the tuned HistGBM hyperparameters.

Run:
    cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_regime_ml_production.py
"""

from __future__ import annotations

from weather_regime_pkg import (HGB_PARAMS_TUNED, OUT_DIR,
                                RegimeForecastTrainer, TrainerConfig,
                                setup_utf8_stdout)


def main() -> None:
    setup_utf8_stdout()
    cfg = TrainerConfig(
        classifier_kind="histgbm_tuned",
        train_end="2023-12-31",
        val_start="2024-01-01",
        val_end="2026-04-30",
        test_start=None,
        test_end=None,
        artifact_path=OUT_DIR / "regime_classifiers_production.pkl",
        extra_artifact_fields={
            "params": HGB_PARAMS_TUNED,
            "purpose": "production live forecasting (no held-out test)",
        },
    )
    RegimeForecastTrainer(cfg).run()


if __name__ == "__main__":
    main()
