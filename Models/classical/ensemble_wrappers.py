"""CM-10 Soft-Voting ensemble wrapper combining diverse calibrated probability estimators."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence
import joblib
import numpy as np

from Contracts.model_contracts import ModelSpec
from Models.base_model import BaseModel


class SoftVotingEnsembleWrapper(BaseModel):
    """Probability-blending ensemble across pre-fitted or joint base models."""

    def __init__(
        self,
        model_id: str,
        models: Sequence[BaseModel],
        weights: Optional[Sequence[float]] = None,
        num_classes: int = 12,
    ) -> None:
        if not models:
            raise ValueError("SoftVotingEnsembleWrapper requires at least one base model.")
        self.models = list(models)
        raw_w = np.ones(len(self.models), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.weights = (raw_w / np.sum(raw_w)).tolist()
        spec = ModelSpec(
            model_id=model_id,
            paradigm="classical",
            architecture_name="VotingClassifier_Soft",
            num_classes=int(num_classes),
            input_shape=self.models[0].spec.input_shape,
            hyperparameters={"base_models": [m.spec.model_id for m in self.models], "weights": self.weights},
            pretrained=False,
        )
        super().__init__(spec)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "SoftVotingEnsembleWrapper":
        for m in self.models:
            m.fit(X_train, y_train, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        blended = np.zeros((len(X), self.spec.num_classes), dtype=np.float64)
        for w, m in zip(self.weights, self.models):
            blended += float(w) * np.asarray(m.predict_proba(X), dtype=np.float64)
        return blended

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def save(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"spec": self.spec, "weights": self.weights, "models": self.models}, p)
        return p

    @classmethod
    def load(cls, path: Path) -> "SoftVotingEnsembleWrapper":
        obj = joblib.load(Path(path))
        return cls(
            model_id=obj["spec"].model_id,
            models=obj["models"],
            weights=obj["weights"],
            num_classes=obj["spec"].num_classes,
        )
