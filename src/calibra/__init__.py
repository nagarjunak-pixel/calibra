"""Calibra: statistically rigorous LLM evaluation.

Paired significance tests, arena leaderboards with confidence intervals, IRT-based efficient
benchmarking, calibration, contamination detection and judge-agreement statistics.
"""

from calibra.arena import bootstrap_leaderboard, bradley_terry, online_elo
from calibra.calibration import brier_decomposition, expected_calibration_error, fit_temperature
from calibra.integrity import MinHasher, cohen_kappa, detect_contamination, krippendorff_alpha, position_bias
from calibra.irt import fit_2pl, predict_accuracy, select_anchors
from calibra.kernels import KernelBridge, get_bridge
from calibra.stats import (
    benjamini_hochberg,
    mcnemar_exact,
    mcnemar_sample_size,
    paired_bootstrap,
    sign_flip_permutation,
    wilson_interval,
)

__version__ = "1.0.0"

__all__ = [
    "KernelBridge",
    "MinHasher",
    "__version__",
    "benjamini_hochberg",
    "bootstrap_leaderboard",
    "bradley_terry",
    "brier_decomposition",
    "cohen_kappa",
    "detect_contamination",
    "expected_calibration_error",
    "fit_2pl",
    "fit_temperature",
    "get_bridge",
    "krippendorff_alpha",
    "mcnemar_exact",
    "mcnemar_sample_size",
    "online_elo",
    "paired_bootstrap",
    "position_bias",
    "predict_accuracy",
    "select_anchors",
    "sign_flip_permutation",
    "wilson_interval",
]
