"""Training-only and CV-fold-only fit scope safeguards integrated with TestSetLock."""

from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional, Set

from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Splitting.test_set_guard import assert_test_set_protected
from Utilities.hashing import compute_canonical_json_sha256


class FitScopeGuard:
    """Enforces outer-train and fold-train isolation for any future stateful preprocessing."""

    def __init__(
        self,
        train_sample_ids: Iterable[str],
        validation_sample_ids: Iterable[str],
        test_sample_ids: Iterable[str],
        cv_fold_train_ids: Optional[Dict[int, Set[str]]] = None,
        cv_fold_val_ids: Optional[Dict[int, Set[str]]] = None,
    ) -> None:
        self.train_sample_ids: Set[str] = {str(s).strip() for s in train_sample_ids}
        self.validation_sample_ids: Set[str] = {str(s).strip() for s in validation_sample_ids}
        self.test_sample_ids: Set[str] = {str(s).strip() for s in test_sample_ids}
        self.cv_fold_train_ids: Dict[int, Set[str]] = {
            int(k): {str(s).strip() for s in v} for k, v in (cv_fold_train_ids or {}).items()
        }
        self.cv_fold_val_ids: Dict[int, Set[str]] = {
            int(k): {str(s).strip() for s in v} for k, v in (cv_fold_val_ids or {}).items()
        }

    def authorize_outer_train_fit(
        self,
        candidate_sample_ids: Iterable[str],
        operation_name: str = "preprocessing_parameter_fitting",
    ) -> FitScopeToken:
        """Authorize fitting strictly on outer `train` samples; reject `validation` and `test`."""
        cand_list = sorted({str(s).strip() for s in candidate_sample_ids})
        cand_set = set(cand_list)
        if not cand_set:
            raise ValueError("Cannot authorize fit scope on empty sample population.")

        # Enforce TestSetLock explicitly
        assert_test_set_protected(
            operation_name=operation_name,
            candidate_sample_ids=cand_set,
            test_sample_ids=self.test_sample_ids,
        )

        val_overlap = cand_set & self.validation_sample_ids
        if val_overlap:
            raise PermissionError(
                f"Fit scope violation: {len(val_overlap)} outer validation sample(s) "
                f"(e.g. {sorted(val_overlap)[:5]}) cannot contribute to parameter fitting."
            )

        non_train = cand_set - self.train_sample_ids
        if non_train:
            raise PermissionError(
                f"Fit scope violation: {len(non_train)} non-training sample(s) "
                f"(e.g. {sorted(non_train)[:5]}) are outside authorized outer train split."
            )

        pop_fp = compute_canonical_json_sha256(
            {"fit_scope": "outer_train_only", "sample_ids": cand_list}
        )
        return FitScopeToken(
            fit_scope="outer_train_only",
            population_fingerprint=pop_fp,
            sample_count=len(cand_list),
            cv_fold_id=None,
            outer_validation_excluded=True,
            outer_test_excluded=True,
            fold_validation_excluded=False,
        )

    def authorize_cv_fold_fit(
        self,
        fold_id: int,
        candidate_sample_ids: Iterable[str],
        operation_name: str = "preprocessing_parameter_fitting",
    ) -> FitScopeToken:
        """Authorize fitting strictly on `fold_id` CV training subset; block fold val & outer val/test."""
        if fold_id not in self.cv_fold_train_ids or fold_id not in self.cv_fold_val_ids:
            raise ValueError(f"Unknown CV fold_id={fold_id}; expected {sorted(self.cv_fold_train_ids.keys())}.")

        cand_list = sorted({str(s).strip() for s in candidate_sample_ids})
        cand_set = set(cand_list)
        if not cand_set:
            raise ValueError("Cannot authorize CV fold fit scope on empty sample population.")

        assert_test_set_protected(
            operation_name=operation_name,
            candidate_sample_ids=cand_set,
            test_sample_ids=self.test_sample_ids,
        )

        if cand_set & self.validation_sample_ids:
            raise PermissionError(f"CV fold {fold_id} fit scope violation: outer validation samples detected.")

        fold_val = self.cv_fold_val_ids[fold_id]
        fold_val_overlap = cand_set & fold_val
        if fold_val_overlap:
            raise PermissionError(
                f"CV fold {fold_id} fit scope violation: {len(fold_val_overlap)} fold-validation sample(s) "
                f"(e.g. {sorted(fold_val_overlap)[:5]}) cannot enter CV training fit."
            )

        allowed_fold_train = self.cv_fold_train_ids[fold_id]
        unauthorized = cand_set - allowed_fold_train
        if unauthorized:
            raise PermissionError(
                f"CV fold {fold_id} fit scope violation: {len(unauthorized)} sample(s) outside fold train set."
            )

        pop_fp = compute_canonical_json_sha256(
            {"fit_scope": "cv_fold_train_only", "fold_id": fold_id, "sample_ids": cand_list}
        )
        return FitScopeToken(
            fit_scope="cv_fold_train_only",
            population_fingerprint=pop_fp,
            sample_count=len(cand_list),
            cv_fold_id=int(fold_id),
            outer_validation_excluded=True,
            outer_test_excluded=True,
            fold_validation_excluded=True,
        )

    def assert_token_valid_for_cv_fold(self, token: FitScopeToken, fold_id: int) -> None:
        """Block reusing an outer-train-fitted artifact inside a CV fold where it leaks fold val."""
        if token.fit_scope == "outer_train_only":
            raise PermissionError(
                f"Cross-validation fit scope violation: outer_train_only artifact ({token.population_fingerprint[:12]}) "
                f"includes fold {fold_id} validation samples and cannot be reused inside CV."
            )
        if token.fit_scope != "cv_fold_train_only" or token.cv_fold_id != fold_id:
            raise PermissionError(
                f"CV fit scope mismatch: expected cv_fold_train_only for fold {fold_id}, "
                f"got fit_scope={token.fit_scope}, cv_fold_id={token.cv_fold_id}."
            )

    def assert_partition_transform_allowed(self, partition: str, for_fitting: bool = False) -> None:
        """Permit validation transformation only (never fitting); permanently block test in Phase 5.1."""
        part = partition.strip().lower()
        if part == "test":
            raise PermissionError(
                "Held-out test partition access is strictly blocked in Phase 5.1 (evaluation-only in Phase 10)."
            )
        if for_fitting and part != "train":
            raise PermissionError(f"Fitting is forbidden on partition '{part}'; only 'train' may fit parameters.")
        if part not in ("train", "validation"):
            raise ValueError(f"Unsupported partition '{partition}'.")

    def run_self_verification_checks(self) -> Dict[str, Any]:
        """Exercise and verify all fit-scope & leakage safeguards on canonical IDs cleanly."""
        results: Dict[str, bool] = {}

        # 1. Outer train fit allowed
        outer_tok = self.authorize_outer_train_fit(self.train_sample_ids)
        results["outer_train_fit_authorized"] = (outer_tok.fit_scope == "outer_train_only")

        # 2. Outer validation fit rejected
        sample_val = sorted(self.validation_sample_ids)[:1]
        try:
            self.authorize_outer_train_fit(sample_val)
            results["outer_validation_fit_blocked"] = False
        except PermissionError:
            results["outer_validation_fit_blocked"] = True

        # 3. Held-out test fit rejected
        sample_test = sorted(self.test_sample_ids)[:1]
        try:
            self.authorize_outer_train_fit(sample_test)
            results["outer_test_fit_blocked"] = False
        except PermissionError:
            results["outer_test_fit_blocked"] = True

        # 4. CV fold-specific fit allowed & fold-val contamination / outer-train reuse blocked
        if 1 in self.cv_fold_train_ids and 1 in self.cv_fold_val_ids:
            cv_tok = self.authorize_cv_fold_fit(1, self.cv_fold_train_ids[1])
            results["cv_fold_1_train_fit_authorized"] = (cv_tok.cv_fold_id == 1)

            try:
                self.authorize_cv_fold_fit(1, sorted(self.cv_fold_val_ids[1])[:1])
                results["cv_fold_val_fit_blocked"] = False
            except PermissionError:
                results["cv_fold_val_fit_blocked"] = True

            try:
                self.assert_token_valid_for_cv_fold(outer_tok, fold_id=1)
                results["outer_train_reuse_in_cv_blocked"] = False
            except PermissionError:
                results["outer_train_reuse_in_cv_blocked"] = True
        else:
            results["cv_fold_1_train_fit_authorized"] = False
            results["cv_fold_val_fit_blocked"] = False
            results["outer_train_reuse_in_cv_blocked"] = False

        passed = all(results.values())
        return {
            "passed": passed,
            "checks": results,
            "outer_train_population_fingerprint": outer_tok.population_fingerprint,
            "outer_train_sample_count": outer_tok.sample_count,
            "outer_validation_sample_count": len(self.validation_sample_ids),
            "outer_test_sample_count": len(self.test_sample_ids),
            "cv_folds_guarded": sorted(self.cv_fold_train_ids.keys()),
            "sample_outer_train_token": asdict(outer_tok),
        }
