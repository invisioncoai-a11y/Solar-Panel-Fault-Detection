"""Abstract base contract for stateless and stateful preprocessing operations."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from Contracts.feature_contracts import FitScopeToken, OperationMetadata
from DAL.Data_Preprocessing.Preprocessing_Validation.input_validator import (
    validate_native_input,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.output_validator import (
    validate_preprocessed_output,
)
from Utilities.hashing import compute_canonical_json_sha256


class BasePreprocessingOperation(ABC):
    """Unified interface for all deterministic DAL preprocessing operations."""

    operation_id: str = "OP-00"
    operation_name: str = "base"
    operation_version: str = "1.0.0"
    input_representation: Dict[str, Any] = {
        "shape": [40, 24],
        "channels": 1,
        "dtype": "uint8",
        "intensity_scale": "0_to_255",
    }
    output_representation: Dict[str, Any] = {
        "shape": [40, 24],
        "channels": 1,
        "dtype": "float32",
        "intensity_scale": "0_to_255",
    }
    requires_fitting: bool = False
    fit_scope: str = "stateless"
    authorized_phase: str = "5.1"

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        self.params: Dict[str, Any] = dict(params or {})
        self._fitted_state: Dict[str, Any] = {}
        self._fit_scope_token: Optional[FitScopeToken] = None
        self._is_fitted: bool = not self.requires_fitting

    def validate_input(self, array: Any) -> None:
        outcome = validate_native_input(
            array,
            expected_height=int(self.input_representation["shape"][0]),
            expected_width=int(self.input_representation["shape"][1]),
            expected_channels=int(self.input_representation["channels"]),
            expected_dtype=str(self.input_representation["dtype"]),
        )
        if not outcome.valid:
            raise ValueError(
                f"Operation '{self.operation_id}' invalid input: {'; '.join(outcome.errors)}"
            )

    def validate_output(self, array: Any) -> None:
        outcome = validate_preprocessed_output(
            array,
            expected_height=int(self.output_representation["shape"][0]),
            expected_width=int(self.output_representation["shape"][1]),
            expected_channels=int(self.output_representation["channels"]),
            expected_dtype=str(self.output_representation["dtype"]),
        )
        if not outcome.valid:
            raise ValueError(
                f"Operation '{self.operation_id}' invalid output: {'; '.join(outcome.errors)}"
            )

    def fit(
        self,
        arrays: Optional[Any] = None,
        fit_scope_token: Optional[FitScopeToken] = None,
    ) -> "BasePreprocessingOperation":
        """Fit dataset-derived parameters strictly from an authorized training population."""
        if not self.requires_fitting:
            return self
        if fit_scope_token is None:
            raise PermissionError(
                f"Stateful operation '{self.operation_id}' requires a verified training FitScopeToken."
            )
        if fit_scope_token.fit_scope not in ("outer_train_only", "cv_fold_train_only"):
            raise PermissionError(
                f"Unauthorized fit_scope '{fit_scope_token.fit_scope}' for operation '{self.operation_id}'."
            )
        self._fit_scope_token = fit_scope_token
        self._fitted_state = self._fit_impl(arrays, fit_scope_token)
        self._is_fitted = True
        return self

    def _fit_impl(self, arrays: Any, fit_scope_token: FitScopeToken) -> Dict[str, Any]:
        """Hook overridden by stateful preprocessing operations."""
        raise NotImplementedError(f"Stateful operation '{self.operation_id}' is not implemented.")

    @abstractmethod
    def transform(self, array: np.ndarray) -> np.ndarray:
        """Apply operation deterministically to one image array without mutating inputs."""

    def fit_transform(
        self,
        array: np.ndarray,
        fit_scope_token: Optional[FitScopeToken] = None,
    ) -> np.ndarray:
        """Fit (if stateful and authorized) and transform deterministically."""
        if self.requires_fitting:
            self.fit([array], fit_scope_token=fit_scope_token)
        return self.transform(array)

    def serialize_fitted_state(self) -> Dict[str, Any]:
        """Serialize parameters and source population provenance deterministically."""
        return {
            "operation_id": self.operation_id,
            "operation_name": self.operation_name,
            "operation_version": self.operation_version,
            "requires_fitting": self.requires_fitting,
            "fit_scope": self.fit_scope,
            "is_fitted": self._is_fitted,
            "population_fingerprint": (
                self._fit_scope_token.population_fingerprint if self._fit_scope_token else None
            ),
            "cv_fold_id": self._fit_scope_token.cv_fold_id if self._fit_scope_token else None,
            "parameters": self.params,
            "fitted_state": self._fitted_state,
        }

    def get_fingerprint(self) -> str:
        """Return canonical SHA-256 operation configuration & fitted state fingerprint."""
        return compute_canonical_json_sha256(
            {
                "operation_id": self.operation_id,
                "operation_name": self.operation_name,
                "operation_version": self.operation_version,
                "input_representation": self.input_representation,
                "output_representation": self.output_representation,
                "requires_fitting": self.requires_fitting,
                "fit_scope": self.fit_scope,
                "authorized_phase": self.authorized_phase,
                "serialized": self.serialize_fitted_state(),
            }
        )

    def to_metadata(self, enabled: bool = True) -> OperationMetadata:
        return OperationMetadata(
            operation_id=self.operation_id,
            operation_name=self.operation_name,
            operation_version=self.operation_version,
            input_representation=dict(self.input_representation),
            output_representation=dict(self.output_representation),
            parameters=dict(self.params),
            requires_fitting=self.requires_fitting,
            fit_scope=self.fit_scope,
            authorized_phase=self.authorized_phase,
            enabled=enabled,
            operation_fingerprint=self.get_fingerprint(),
        )
