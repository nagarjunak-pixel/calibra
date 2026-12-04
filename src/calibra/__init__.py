"""Calibra: statistically rigorous LLM evaluation.

Paired significance tests, arena leaderboards with confidence intervals, IRT-based efficient
benchmarking, calibration, contamination detection, story-blind receipt verification, Vernier
leaderboard resolution, cross-backend parity, and judge-agreement statistics.
"""

from calibra.arena import bootstrap_leaderboard, bradley_terry, online_elo
from calibra.calibration import brier_decomposition, expected_calibration_error, fit_temperature
from calibra.cross_backend_parity import (
    CrossBackendParityReport,
    audit_cross_backend_parity,
    bf16_ulp_step,
    round_to_bf16,
)
from calibra.information_partition_judge import (
    InformationPartitionAuditReport,
    audit_information_partition_contamination,
    exact_tie_aware_auroc,
)
from calibra.integrity import MinHasher, cohen_kappa, detect_contamination, krippendorff_alpha, position_bias
from calibra.irt import fit_2pl, predict_accuracy, select_anchors
from calibra.kernels import KernelBridge, get_bridge
from calibra.offset_bias_audit import (
    OffsetBiasAuditReport,
    audit_offset_prior_bias,
    debias_probabilities_with_null_prior,
)
from calibra.receipt_atomic_judge import (
    MultiTrialReliability,
    ReceiptVerdict,
    ToolReceipt,
    compute_multi_trial_reliability,
    evaluate_receipt_batch,
    evaluate_tool_receipt,
    is_unicode_script_clean,
    unbiased_pass_at_k,
    unbiased_pass_hat_k,
)
from calibra.stats import (
    benjamini_hochberg,
    mcnemar_exact,
    mcnemar_sample_size,
    paired_bootstrap,
    sign_flip_permutation,
    wilson_interval,
)
from calibra.vernier_resolution import ModelRankEntry, VernierResolutionReport, vernier_rank_audit

__version__ = "1.3.0"

__all__ = [
    "CrossBackendParityReport",
    "InformationPartitionAuditReport",
    "KernelBridge",
    "MinHasher",
    "ModelRankEntry",
    "MultiTrialReliability",
    "OffsetBiasAuditReport",
    "ReceiptVerdict",
    "ToolReceipt",
    "VernierResolutionReport",
    "__version__",
    "audit_cross_backend_parity",
    "audit_information_partition_contamination",
    "audit_offset_prior_bias",
    "benjamini_hochberg",
    "bf16_ulp_step",
    "bootstrap_leaderboard",
    "bradley_terry",
    "brier_decomposition",
    "cohen_kappa",
    "compute_multi_trial_reliability",
    "debias_probabilities_with_null_prior",
    "detect_contamination",
    "evaluate_receipt_batch",
    "evaluate_tool_receipt",
    "exact_tie_aware_auroc",
    "expected_calibration_error",
    "fit_2pl",
    "fit_temperature",
    "get_bridge",
    "is_unicode_script_clean",
    "krippendorff_alpha",
    "mcnemar_exact",
    "mcnemar_sample_size",
    "online_elo",
    "paired_bootstrap",
    "position_bias",
    "predict_accuracy",
    "round_to_bf16",
    "select_anchors",
    "sign_flip_permutation",
    "unbiased_pass_at_k",
    "unbiased_pass_hat_k",
    "vernier_rank_audit",
    "wilson_interval",
]
