"""LightGBM variant of the regime forecaster (drop-in for HistGBM).

Saves regime_classifiers_lgbm.pkl. Same splits/features/evaluation; LGBM uses
the tuned hyperparameters mapped from the HistGBM search.

Run:
    cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_regime_ml_lgbm.py
"""

from __future__ import annotations

from weather_regime_pkg import (LGBM_PARAMS, OUT_DIR, RegimeForecastTrainer,
                                TrainerConfig, setup_utf8_stdout)


def main() -> None:
    setup_utf8_stdout()
    cfg = TrainerConfig(
        classifier_kind="lgbm",
        artifact_path=OUT_DIR / "regime_classifiers_lgbm.pkl",
        reliability_path=OUT_DIR / "regime_reliability_lgbm.png",
        extra_artifact_fields={"lgbm_params": LGBM_PARAMS},
    )
    RegimeForecastTrainer(cfg).run()


if __name__ == "__main__":
    main()
