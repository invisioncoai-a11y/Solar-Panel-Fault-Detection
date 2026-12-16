"""Uniform wrappers for CM-01..CM-08 classical pattern recognition classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from Contracts.model_contracts import ModelSpec
from Models.base_model import BaseModel


def _build_sklearn_estimator(
    estimator_name: str,
    hyperparameters: Dict[str, Any],
    seed: int,
) -> Any:
    hp = dict(hyperparameters)
    if estimator_name == "LogisticRegression":
        return LogisticRegression(
            C=float(hp.get("C", 1.0)),
            max_iter=int(hp.get("max_iter", 1000)),
            tol=float(hp.get("tol", 1.0e-3)),
            class_weight=hp.get("class_weight", "balanced"),
            random_state=seed,
        )
    if estimator_name == "LinearSVC_Calibrated":
        base = LinearSVC(
            C=float(hp.get("C", 1.0)),
            class_weight=hp.get("class_weight", "balanced"),
            dual=hp.get("dual", False),
            tol=float(hp.get("tol", 1.0e-3)),
            max_iter=int(hp.get("max_iter", 2000)),
            random_state=seed,
        )
        cv_cal = int(hp.get("cv", 3))
        if cv_cal <= 1:
            return base
        return CalibratedClassifierCV(base, cv=cv_cal, method="sigmoid")
    if estimator_name == "SVC_RBF":
        return SVC(
            C=float(hp.get("C", 10.0)),
            gamma=hp.get("gamma", "scale"),
            kernel="rbf",
            class_weight=hp.get("class_weight", "balanced"),
            probability=bool(hp.get("probability", True)),
            cache_size=512,
            random_state=seed,
        )
    if estimator_name == "RandomForestClassifier":
        return RandomForestClassifier(
            n_estimators=int(hp.get("n_estimators", 200)),
            max_depth=hp.get("max_depth", None),
            min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
            max_features=hp.get("max_features", "sqrt"),
            class_weight=hp.get("class_weight", "balanced"),
            n_jobs=int(hp.get("n_jobs", -1)),
            random_state=seed,
        )
    if estimator_name == "KNeighborsClassifier":
        return KNeighborsClassifier(
            n_neighbors=int(hp.get("n_neighbors", 5)),
            metric=str(hp.get("metric", "euclidean")),
            weights=str(hp.get("weights", "distance")),
            n_jobs=int(hp.get("n_jobs", -1)),
        )
    if estimator_name == "DecisionTreeClassifier":
        return DecisionTreeClassifier(
            max_depth=hp.get("max_depth", 12),
            min_samples_leaf=int(hp.get("min_samples_leaf", 5)),
            class_weight=hp.get("class_weight", "balanced"),
            random_state=seed,
        )
    if estimator_name == "GaussianNB":
        return GaussianNB(var_smoothing=float(hp.get("var_smoothing", 1.0e-9)))
    if estimator_name == "LinearDiscriminantAnalysis":
        return LinearDiscriminantAnalysis(
            solver=str(hp.get("solver", "lsqr")),
            shrinkage=hp.get("shrinkage", "auto"),
        )
    if estimator_name == "HistGradientBoostingClassifier":
        return HistGradientBoostingClassifier(
            max_iter=int(hp.get("max_iter", 200)),
            learning_rate=float(hp.get("learning_rate", 0.05)),
            max_depth=hp.get("max_depth", 6),
            class_weight=hp.get("class_weight", "balanced"),
            random_state=seed,
        )
    raise ValueError(f"Unsupported classical estimator '{estimator_name}'.")


class ClassicalModelWrapper(BaseModel):
    """Scikit-learn classifier wrapper conforming to BaseModel."""

    def __init__(self, spec: ModelSpec, seed: int = 42) -> None:
        super().__init__(spec)
        self.seed = int(seed)
        self.estimator = _build_sklearn_estimator(
            spec.architecture_name, spec.hyperparameters, seed=self.seed
        )
        self.classes_: Optional[np.ndarray] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "ClassicalModelWrapper":
        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        if sample_weight is not None and self.spec.architecture_name not in ("KNeighborsClassifier",):
            try:
                self.estimator.fit(X, y, sample_weight=sample_weight)
            except TypeError:
                self.estimator.fit(X, y)
        else:
            self.estimator.fit(X, y)
        self.classes_ = np.asarray(getattr(self.estimator, "classes_", np.arange(self.spec.num_classes)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(np.asarray(X, dtype=np.float32)), dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_probs = np.asarray(
            self.estimator.predict_proba(np.asarray(X, dtype=np.float32)), dtype=np.float64
        )
        if raw_probs.shape[1] == self.spec.num_classes:
            return raw_probs
        # Align missing classes safely on small CV subsets
        aligned = np.zeros((raw_probs.shape[0], self.spec.num_classes), dtype=np.float64)
        if self.classes_ is not None:
            for j, c in enumerate(self.classes_):
                if 0 <= int(c) < self.spec.num_classes:
                    aligned[:, int(c)] = raw_probs[:, j]
        return aligned

    def save(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"spec": self.spec, "seed": self.seed, "estimator": self.estimator, "classes_": self.classes_}, p)
        return p

    @classmethod
    def load(cls, path: Path) -> "ClassicalModelWrapper":
        obj = joblib.load(Path(path))
        inst = cls(spec=obj["spec"], seed=obj["seed"])
        inst.estimator = obj["estimator"]
        inst.classes_ = obj["classes_"]
        return inst


def create_classical_model(
    model_id: str,
    estimator_name: str,
    num_classes: int,
    input_dim: int,
    hyperparameters: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> ClassicalModelWrapper:
    spec = ModelSpec(
        model_id=model_id,
        paradigm="classical",
        architecture_name=estimator_name,
        num_classes=int(num_classes),
        input_shape=(int(input_dim),),
        hyperparameters=dict(hyperparameters or {}),
        pretrained=False,
    )
    return ClassicalModelWrapper(spec=spec, seed=seed)
