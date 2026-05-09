"""KCOS regime-forecast package: state classification, Markov baselines,
feature engineering, calibrated ML training, NWS soft-blend.

Entry points:
    RegimeForecastTrainer + TrainerConfig  -- end-to-end training
    fetch_acis                             -- ACIS data with cache
    classify, build_doy_terciles           -- state classification
    fit_transitions, fit_climatology       -- Markov / climatology baselines
    nws_to_probs, blend, search_best_w     -- NWS soft conversion + blend
"""

from __future__ import annotations

from ._io import setup_utf8_stdout
from .acis import (CACHE_DIR, END_DATE, START_DATE, STATION, fetch_acis)
from .features import (build_features, doy_climatology_temp, split_by_date,
                       targets_for_horizon)
from .markov import (LAPLACE_ALPHA, N_STATES, fit_climatology, fit_transitions,
                     matrix_power, mixing_time, predict_h_step,
                     stationary_distribution, total_variation_decay)
from .metrics import (baseline_predictions, brier, evaluate,
                      expected_calibration_error, logloss, multiclass_brier,
                      reliability_data, topk_correct)
from .nws import (POP_DRY_MAX, POP_HEAVY_MIN, TEMP_MASS_ADJACENT,
                  TEMP_MASS_FAR, TEMP_MASS_TARGET, blend,
                  estimate_p_heavy_given_wet, fetch_latest_nws_snapshot,
                  nws_to_probs, pop_to_tier, search_best_w)
from .state_classifier import (DOY_WINDOW, PRECIP_DRY_MAX, PRECIP_LIGHT_MAX,
                               STATE_LABELS, avg_temp, build_doy_terciles,
                               classify, doy, precip_tier, temp_tier)
from .trainer import (HGB_PARAMS_DEFAULT, HGB_PARAMS_TUNED, LGBM_PARAMS,
                      OUT_DIR, RegimeForecastTrainer, TrainerConfig)

# Default HORIZONS, used by the live forecast scripts.
HORIZONS: tuple[int, ...] = (1, 3, 7)
NEIGHBOR_STATIONS: tuple[str, ...] = ("KPUB", "KDEN", "KAPA")

__all__ = [
    # io
    "setup_utf8_stdout",
    # acis
    "CACHE_DIR", "END_DATE", "START_DATE", "STATION", "fetch_acis",
    # state classifier
    "DOY_WINDOW", "PRECIP_DRY_MAX", "PRECIP_LIGHT_MAX", "STATE_LABELS",
    "avg_temp", "build_doy_terciles", "classify", "doy", "precip_tier",
    "temp_tier",
    # markov
    "LAPLACE_ALPHA", "N_STATES", "fit_climatology", "fit_transitions",
    "matrix_power", "mixing_time", "predict_h_step",
    "stationary_distribution", "total_variation_decay",
    # features
    "build_features", "doy_climatology_temp", "split_by_date",
    "targets_for_horizon",
    # metrics
    "baseline_predictions", "brier", "evaluate", "expected_calibration_error",
    "logloss", "multiclass_brier", "reliability_data", "topk_correct",
    # nws
    "POP_DRY_MAX", "POP_HEAVY_MIN", "TEMP_MASS_ADJACENT", "TEMP_MASS_FAR",
    "TEMP_MASS_TARGET", "blend", "estimate_p_heavy_given_wet",
    "fetch_latest_nws_snapshot", "nws_to_probs", "pop_to_tier",
    "search_best_w",
    # trainer
    "HGB_PARAMS_DEFAULT", "HGB_PARAMS_TUNED", "LGBM_PARAMS", "OUT_DIR",
    "RegimeForecastTrainer", "TrainerConfig",
    # convenience
    "HORIZONS", "NEIGHBOR_STATIONS",
]
