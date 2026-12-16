"""FeatureEngineeringCore orchestrator for domain feature extraction and train-only reduction."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from Contracts.feature_contracts import FeatureMatrix, FitScopeToken
from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import (
    ComposedPreprocessingPipeline,
    build_integrated_pipeline,
)
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from Feature_Engineering.dimensionality_reduction import FeatureReductionPipeline
from Feature_Engineering.feature_registry import FeatureRegistry
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved


class FeatureEngineeringCore:
    """Authoritative orchestrator for Phase 6 domain PV feature extraction & train-only reduction."""

    TARGET_PHASE = "6"

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = (
            Path(project_root).resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[1]
        )
        self.registry = FeatureRegistry(self.project_root / "Configuration" / "feature_sets.yaml")

    def build_pipeline(self, preprocessing_id: str) -> ComposedPreprocessingPipeline:
        assert_phase_approved(self.TARGET_PHASE)
        return build_integrated_pipeline(
            preprocessing_id,
            self.project_root / "Configuration" / "integrated_pipelines.yaml",
        )

    def extract_from_arrays(
        self,
        images: Sequence[np.ndarray],
        feature_set_id: str = "F_all_core",
        split_role: str = "train",
        image_ids: Optional[Sequence[str]] = None,
        y_12: Optional[np.ndarray] = None,
        y_bin: Optional[np.ndarray] = None,
        group_ids: Optional[Sequence[str]] = None,
        preprocessing_id: str = "P1",
    ) -> Tuple[FeatureMatrix, float]:
        assert_phase_approved(self.TARGET_PHASE)
        t0 = time.perf_counter()
        fm = self.registry.extract_feature_set(
            images=images,
            feature_set_id=feature_set_id,
            split_role=split_role,
            image_ids=image_ids,
            y_12=y_12,
            y_bin=y_bin,
            group_ids=group_ids,
            preprocessing_id=preprocessing_id,
        )
        elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(images))
        return fm, float(elapsed_ms)

    def build_train_val_feature_matrices(
        self,
        acq_config: Any,
        pre_config: Any,
        preprocessing_id: str = "P1",
        feature_set_id: str = "F_all_core",
        cache_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Extract train & val features deterministically with Train-only preprocessing fit (0 test decodes)."""
        assert_phase_approved(self.TARGET_PHASE)
        loader = PartitionAwareLoader(acq_config=acq_config, pre_config=pre_config)
        bundle = loader.validate_and_load_manifests()
        fit_guard = FitScopeGuard(
            train_sample_ids=[r.original_sample_id for r in bundle.train_refs],
            validation_sample_ids=[r.original_sample_id for r in bundle.validation_refs],
            test_sample_ids=bundle.test_sample_ids,
            cv_fold_train_ids=bundle.cv_fold_train_ids,
            cv_fold_val_ids=bundle.cv_fold_val_ids,
        )

        raw_train = [x for _, x in loader.iter_partition_samples("train")]
        raw_val = [x for _, x in loader.iter_partition_samples("validation")]
        for arr in raw_train + raw_val:
            arr.setflags(write=False)

        pipe = self.build_pipeline(preprocessing_id)
        if pipe.requires_fitting:
            tok = fit_guard.authorize_outer_train_fit(
                [r.original_sample_id for r in bundle.train_refs],
                operation_name="preprocessing_parameter_fitting",
            )
            pipe.fit(raw_train, fit_scope_token=tok)

        proc_train = [pipe.transform(x) for x in raw_train]
        proc_val = [pipe.transform(x) for x in raw_val]

        fm_train, ms_train = self.extract_from_arrays(
            proc_train,
            feature_set_id=feature_set_id,
            split_role="train",
            image_ids=[r.original_sample_id for r in bundle.train_refs],
            y_12=np.array([r.multiclass_label_id for r in bundle.train_refs], dtype=np.int64),
            y_bin=np.array([r.binary_label_id for r in bundle.train_refs], dtype=np.int64),
            group_ids=[r.similarity_group_id for r in bundle.train_refs],
            preprocessing_id=preprocessing_id,
        )
        fm_val, ms_val = self.extract_from_arrays(
            proc_val,
            feature_set_id=feature_set_id,
            split_role="validation",
            image_ids=[r.original_sample_id for r in bundle.validation_refs],
            y_12=np.array([r.multiclass_label_id for r in bundle.validation_refs], dtype=np.int64),
            y_bin=np.array([r.binary_label_id for r in bundle.validation_refs], dtype=np.int64),
            group_ids=[r.similarity_group_id for r in bundle.validation_refs],
            preprocessing_id=preprocessing_id,
        )

        # Save cache metadata if requested
        if cache_dir is not None:
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cdir / f"{preprocessing_id}__{feature_set_id}__train_val.npz",
                X_train=fm_train.X,
                y12_train=fm_train.y_12,
                ybin_train=fm_train.y_bin,
                X_val=fm_val.X,
                y12_val=fm_val.y_12,
                ybin_val=fm_val.y_bin,
            )
            atomic_write_json(
                cdir / f"{preprocessing_id}__{feature_set_id}__schema.json",
                {
                    "preprocessing_id": preprocessing_id,
                    "feature_set_id": feature_set_id,
                    "dim": fm_train.schema.total_dim,
                    "feature_names": fm_train.schema.feature_names,
                    "group_counts": {k: len(v) for k, v in fm_train.schema.group_map.items()},
                    "train_sha256": fm_train.matrix_sha256,
                    "val_sha256": fm_val.matrix_sha256,
                    "ms_per_img_train": round(ms_train, 4),
                    "ms_per_img_val": round(ms_val, 4),
                    "test_images_decoded": 0,
                },
            )

        return {
            "train": fm_train,
            "validation": fm_val,
            "pipeline": pipe,
            "bundle": bundle,
            "fit_guard": fit_guard,
            "ms_per_img_train": ms_train,
            "ms_per_img_val": ms_val,
        }

    @staticmethod
    def build_reducer(
        reduction_id: str = "R0_scale_only",
        **kwargs: Any,
    ) -> FeatureReductionPipeline:
        return FeatureReductionPipeline(reduction_id=reduction_id, **kwargs)
