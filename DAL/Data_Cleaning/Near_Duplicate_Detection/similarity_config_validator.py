"""Runtime similarity and policy validator for Phase 4.6 Near-Duplicate Detection."""

from typing import List

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    NearDuplicateDetectionConfig,
)

SUPPORTED_POLICIES = frozenset({
    "conservative_multisignal_v1",
    "strict_multisignal_v1",
    "balanced_ssim_rmse_v1",
    "rmse_le_2_0_only",
})


def validate_similarity_runtime_config(
    acq_config: DatasetAcquisitionConfig,
    near_config: NearDuplicateDetectionConfig,
) -> List[str]:
    """Validate runtime parameter compatibility against native image dimensions and policy rules."""
    errors: List[str] = []

    min_dim = min(acq_config.expected_width, acq_config.expected_height)
    if near_config.ssim_window_size > min_dim:
        errors.append(
            f"SSIM window_size={near_config.ssim_window_size} exceeds min image dimension {min_dim}."
        )
    if near_config.ssim_data_range != 255:
        errors.append(
            f"Expected native uint8 ssim_data_range=255, got {near_config.ssim_data_range}."
        )
    if near_config.max_rmse_threshold < max(near_config.rmse_thresholds):
        errors.append(
            f"max_rmse_threshold={near_config.max_rmse_threshold} is smaller than max of "
            f"rmse_thresholds={near_config.rmse_thresholds}."
        )
    if not (0.0 <= near_config.tier1_min_ssim <= 1.0) or not (0.0 <= near_config.tier2_min_ssim <= 1.0):
        errors.append("SSIM tier thresholds must lie in [0.0, 1.0].")
    if near_config.tier1_min_ssim < near_config.tier2_min_ssim:
        errors.append("Require tier1_min_ssim >= tier2_min_ssim.")
    if near_config.tier1_max_hash_dist > near_config.tier2_max_hash_dist:
        errors.append("Require tier1_max_hash_dist <= tier2_max_hash_dist.")
    if near_config.primary_grouping_policy_name not in SUPPORTED_POLICIES:
        errors.append(
            f"Unsupported primary_grouping_policy_name '{near_config.primary_grouping_policy_name}'. "
            f"Allowed: {sorted(SUPPORTED_POLICIES)}."
        )
    return errors
