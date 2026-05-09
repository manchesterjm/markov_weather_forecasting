"""Train + calibrate the test-evaluated regime classifier (HistGBM).

Splits: train 1948-04-01 .. 2020-12-31, val 2021-01-01 .. 2022-12-31,
test 2023-01-01 .. 2025-12-31. Saves regime_classifiers.pkl.

Run:
    cd /mnt/d/Scripts && /mnt/d/Python313/python.exe weather_regime_ml.py
"""

from __future__ import annotations

from weather_regime_pkg import RegimeForecastTrainer, TrainerConfig, setup_utf8_stdout


def main() -> None:
    setup_utf8_stdout()
    RegimeForecastTrainer(TrainerConfig(classifier_kind="histgbm")).run()


if __name__ == "__main__":
    main()
