"""Cryptographic fitted-state contract factory for stateful N4, N5, and N6 normalization."""

from typing import Any, Dict, Optional

from Contracts.feature_contracts import FitScopeToken, FittedNormalizationState
from Utilities.hashing import compute_canonical_json_sha256


def build_fitted_normalization_state(
    pipeline_id: str,
    operation_id: str,
    operation_version: str,
    fit_scope_token: FitScopeToken,
    dataset_version: str,
    split_version: str,
    source_fingerprints: Dict[str, str],
    fit_pixel_count: int,
    fitted_parameters: Dict[str, float],
    numerical_conventions: Dict[str, Any],
    config_fingerprint: str,
) -> FittedNormalizationState:
    """Build immutable, canonically hashed FittedNormalizationState provenance artifact."""
    payload = {
        "pipeline_id": pipeline_id,
        "operation_id": operation_id,
        "operation_version": operation_version,
        "fit_scope": fit_scope_token.fit_scope,
        "cv_fold_id": fit_scope_token.cv_fold_id,
        "dataset_version": dataset_version,
        "split_version": split_version,
        "dataset_version_fingerprint": source_fingerprints["dataset_version_fingerprint"],
        "split_fingerprint": source_fingerprints["split_fingerprint"],
        "cv_fingerprint": source_fingerprints["cv_fingerprint"],
        "fit_population_fingerprint": fit_scope_token.population_fingerprint,
        "fit_sample_count": int(fit_scope_token.sample_count),
        "fit_pixel_count": int(fit_pixel_count),
        "fitted_parameters": fitted_parameters,
        "numerical_conventions": numerical_conventions,
        "config_fingerprint": config_fingerprint,
    }
    state_fp = compute_canonical_json_sha256(payload)
    return FittedNormalizationState(
        pipeline_id=pipeline_id,
        operation_id=operation_id,
        operation_version=operation_version,
        fit_scope=fit_scope_token.fit_scope,
        cv_fold_id=fit_scope_token.cv_fold_id,
        dataset_version=dataset_version,
        split_version=split_version,
        dataset_version_fingerprint=source_fingerprints["dataset_version_fingerprint"],
        split_fingerprint=source_fingerprints["split_fingerprint"],
        cv_fingerprint=source_fingerprints["cv_fingerprint"],
        fit_population_fingerprint=fit_scope_token.population_fingerprint,
        fit_sample_count=int(fit_scope_token.sample_count),
        fit_pixel_count=int(fit_pixel_count),
        fitted_parameters=fitted_parameters,
        numerical_conventions=numerical_conventions,
        config_fingerprint=config_fingerprint,
        fitted_state_fingerprint=state_fp,
    )
