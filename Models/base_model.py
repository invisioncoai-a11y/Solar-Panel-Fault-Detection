"""Uniform BaseModel contract for classical ML and deep learning wrappers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict
import numpy as np

from Contracts.model_contracts import ModelSpec


class BaseModel(ABC):
    """Unified interface supporting fit, predict, predict_proba, and serialization."""

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "BaseModel":
        """Train model strictly on authorized training data."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict discrete integer class IDs."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probability matrix of shape (N, num_classes)."""

    def get_params(self) -> Dict[str, Any]:
        return dict(self.spec.hyperparameters)

    @abstractmethod
    def save(self, path: Path) -> Path:
        """Persist trained model artifact."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "BaseModel":
        """Restore persisted model artifact."""
