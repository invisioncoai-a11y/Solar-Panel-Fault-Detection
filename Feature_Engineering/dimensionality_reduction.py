"""Zero-leakage feature scaling, variance filtering, correlation pruning, MI selection, PCA, and LDA."""

from __future__ import annotations

from functools import partial
from typing import Any, List, Optional, Sequence
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import RobustScaler, StandardScaler

from Contracts.feature_contracts import FitScopeToken, ReductionPipelineArtifact
from DAL.Data_Splitting.test_set_guard import assert_test_set_protected


class FeatureReductionPipeline:
    """Strictly train-only / CV-fold-only feature transformation pipeline."""

    def __init__(
        self,
        reduction_id: str = "R0_scale_only",
        method: str = "none",
        scaler_type: str = "standard",
        variance_threshold: float = 1.0e-8,
        corr_threshold: float = 0.95,
        mi_top_k: Optional[int] = None,
        pca_n_components: Optional[float | int] = None,
        lda_n_components: Optional[int] = None,
        random_state: int = 42,
    ) -> None:
        self.reduction_id = str(reduction_id)
        self.method = str(method)
        self.scaler_type = str(scaler_type)
        self.variance_threshold = float(variance_threshold)
        self.corr_threshold = float(corr_threshold)
        self.mi_top_k = mi_top_k
        self.pca_n_components = pca_n_components
        self.lda_n_components = lda_n_components
        self.random_state = int(random_state)

        self.is_fitted = False
        self.fit_scope_token: Optional[FitScopeToken] = None
        self.input_dim: int = 0
        self.output_dim: int = 0
        self.var_mask_: Optional[np.ndarray] = None
        self.scaler_: Any = None
        self.corr_keep_mask_: Optional[np.ndarray] = None
        self.mi_selector_: Optional[SelectKBest] = None
        self.pca_: Optional[PCA] = None
        self.lda_: Optional[LinearDiscriminantAnalysis] = None
        self.kept_feature_names_: Optional[List[str]] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        fit_scope_token: Optional[FitScopeToken] = None,
        candidate_sample_ids: Optional[Sequence[str]] = None,
        test_sample_ids: Optional[Sequence[str]] = None,
    ) -> "FeatureReductionPipeline":
        if test_sample_ids is not None and candidate_sample_ids is not None:
            assert_test_set_protected(
                operation_name="feature_scaler_fitting",
                candidate_sample_ids=candidate_sample_ids,
                test_sample_ids=test_sample_ids,
            )
        if fit_scope_token is not None:
            if not fit_scope_token.outer_test_excluded or not fit_scope_token.outer_validation_excluded:
                raise PermissionError("FeatureReductionPipeline fit requires validation and test exclusion.")
            self.fit_scope_token = fit_scope_token

        X = np.asarray(X_train, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError(f"Expected 2D X_train with >=2 rows, got {X.shape}.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X_train contains non-finite values.")

        self.input_dim = int(X.shape[1])
        names = list(feature_names) if feature_names is not None else [f"f_{i}" for i in range(self.input_dim)]

        # Stage 1: VarianceThreshold
        vars_ = np.var(X, axis=0)
        self.var_mask_ = vars_ > self.variance_threshold
        if not np.any(self.var_mask_):
            # Keep first feature cleanly if all constant in tiny synthetic fixture
            self.var_mask_[0] = True
        X_cur = X[:, self.var_mask_]
        names_cur = [n for n, m in zip(names, self.var_mask_) if m]

        # Stage 2: Scaler (fit strictly on train)
        if self.scaler_type == "robust":
            self.scaler_ = RobustScaler()
        elif self.scaler_type == "none":
            self.scaler_ = None
        else:
            self.scaler_ = StandardScaler()
        if self.scaler_ is not None:
            X_cur = self.scaler_.fit_transform(X_cur)

        # Stage 3: Correlation Pruning (requires y_train or variance ranking)
        self.corr_keep_mask_ = np.ones(X_cur.shape[1], dtype=bool)
        if self.method == "corr_prune" and X_cur.shape[1] > 1:
            corr = np.abs(np.corrcoef(X_cur, rowvar=False))
            corr = np.nan_to_num(corr, nan=0.0)
            if y_train is not None:
                f_scores, _ = f_classif(X_cur, y_train)
                scores = np.nan_to_num(f_scores, nan=0.0)
            else:
                scores = np.var(X_cur, axis=0)
            order = np.argsort(-scores)
            kept = np.ones(X_cur.shape[1], dtype=bool)
            for idx_pos, i in enumerate(order):
                if not kept[i]:
                    continue
                for j in order[idx_pos + 1 :]:
                    if kept[j] and corr[i, j] > self.corr_threshold:
                        kept[j] = False
            self.corr_keep_mask_ = kept
            X_cur = X_cur[:, self.corr_keep_mask_]
            names_cur = [n for n, m in zip(names_cur, self.corr_keep_mask_) if m]

        # Stage 4: Mutual Information Top-K
        self.mi_selector_ = None
        if self.method == "mi_topk":
            if y_train is None:
                raise ValueError("y_train is required for Mutual Information selection.")
            k = min(int(self.mi_top_k or 100), X_cur.shape[1])
            score_fn = partial(mutual_info_classif, random_state=self.random_state)
            self.mi_selector_ = SelectKBest(score_func=score_fn, k=k)
            X_cur = self.mi_selector_.fit_transform(X_cur, y_train)
            mask = self.mi_selector_.get_support()
            names_cur = [n for n, m in zip(names_cur, mask) if m]

        # Stage 5a: PCA
        self.pca_ = None
        if self.method == "pca":
            n_comp = self.pca_n_components if self.pca_n_components is not None else 0.95
            if isinstance(n_comp, int):
                n_comp = min(n_comp, X_cur.shape[0], X_cur.shape[1])
            self.pca_ = PCA(n_components=n_comp, svd_solver="full", random_state=self.random_state)
            X_cur = self.pca_.fit_transform(X_cur)
            names_cur = [f"pca_{i:03d}" for i in range(X_cur.shape[1])]

        # Stage 5b: LDA Fisher discriminant subspace (d <= C - 1)
        self.lda_ = None
        if self.method == "lda":
            if y_train is None:
                raise ValueError("y_train is required for LDA subspace projection.")
            n_classes = int(len(np.unique(y_train)))
            max_rank = max(1, min(X_cur.shape[1], n_classes - 1))
            req = int(self.lda_n_components) if self.lda_n_components is not None else max_rank
            n_comp = min(req, max_rank)
            try:
                self.lda_ = LinearDiscriminantAnalysis(
                    solver="eigen",
                    shrinkage="auto",
                    n_components=n_comp,
                )
                X_cur = self.lda_.fit_transform(X_cur, y_train)
            except np.linalg.LinAlgError:
                self.lda_ = LinearDiscriminantAnalysis(
                    solver="svd",
                    n_components=n_comp,
                )
                X_cur = self.lda_.fit_transform(X_cur, y_train)
            names_cur = [f"lda_{i:02d}" for i in range(X_cur.shape[1])]

        self.kept_feature_names_ = names_cur
        self.output_dim = int(X_cur.shape[1])
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.var_mask_ is None or self.corr_keep_mask_ is None:
            raise PermissionError("FeatureReductionPipeline must be fitted strictly on training data before transform().")
        X_cur = np.asarray(X, dtype=np.float64)[:, self.var_mask_]
        if self.scaler_ is not None:
            X_cur = self.scaler_.transform(X_cur)
        X_cur = X_cur[:, self.corr_keep_mask_]
        if self.mi_selector_ is not None:
            X_cur = self.mi_selector_.transform(X_cur)
        if self.pca_ is not None:
            X_cur = self.pca_.transform(X_cur)
        if self.lda_ is not None:
            X_cur = self.lda_.transform(X_cur)
        return np.asarray(X_cur, dtype=np.float32)

    def fit_transform(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None, **kwargs: Any) -> np.ndarray:
        self.fit(X_train, y_train=y_train, **kwargs)
        return self.transform(X_train)

    def to_artifact(self, fit_split: str = "train", fitted_state_path: Optional[str] = None) -> ReductionPipelineArtifact:
        var_sum = (
            float(np.sum(self.pca_.explained_variance_ratio_))
            if self.pca_ is not None
            else None
        )
        return ReductionPipelineArtifact(
            reduction_id=self.reduction_id,
            method=self.method,  # type: ignore[arg-type]
            fit_split=fit_split,
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            kept_feature_names=list(self.kept_feature_names_ or []),
            explained_variance_ratio_sum=var_sum,
            fitted_state_path=fitted_state_path,
        )
