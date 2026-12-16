"""Phase 5.2 Comprehensive Unit & Integration Tests for Independent N1-N7 Normalizations."""

import ast
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image
import yaml

from Configuration.schema_validator import ConfigurationError, ConfigurationValidator
from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Normalization.fixed_range_scaling import (
    FixedRangeScalingOperation,
)
from DAL.Data_Preprocessing.Normalization.global_percentile_normalization import (
    GlobalPercentileNormalizationOperation,
)
from DAL.Data_Preprocessing.Normalization.global_robust_scaling import (
    GlobalRobustScalingOperation,
)
from DAL.Data_Preprocessing.Normalization.global_zscore import GlobalZScoreOperation
from DAL.Data_Preprocessing.Normalization.normalization_statistics import (
    compute_histogram_256,
    histogram_mean_std,
    histogram_quantile,
)
from DAL.Data_Preprocessing.Normalization.per_image_minmax import (
    PerImageMinMaxOperation,
)
from DAL.Data_Preprocessing.Normalization.per_image_percentile_normalization import (
    PerImagePercentileNormalizationOperation,
)
from DAL.Data_Preprocessing.Normalization.per_image_zscore import (
    PerImageZScoreOperation,
)
from DAL.dal_core import DALCore
import RUN
from Utilities.hashing import compute_file_sha256
from Utilities.phase_guard import PhaseLockError, assert_phase_approved

ALL_CLASSES = [
    "Cell", "Cell-Multi", "Cracking", "Hot-Spot",
    "Hot-Spot-Multi", "Shadowing", "Diode", "Diode-Multi",
    "Vegetation", "Soiling", "Offline-Module", "No-Anomaly",
]


def _encode_gray_jpeg(arr: np.ndarray, quality: int = 100) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _create_temp_phase52_workspace(tmp_dir: Path) -> tuple[Path, Path, dict]:
    """Create isolated workspace through Phase 5.1 P0 and configure verified Phase 5.2."""
    rng = np.random.default_rng(502)
    images_map: dict[str, bytes] = {}
    labels_map: dict[str, str] = {}
    idx = 0
    for c_idx, cls_name in enumerate(ALL_CLASSES):
        for k in range(30):
            if c_idx == 0 and k == 0:
                # Constant image to exercise zero-span fallback in N2/N3/N7 cleanly
                arr = np.full((40, 24), 120, dtype=np.uint8)
            else:
                arr = rng.integers(15 + c_idx * 4, 240, size=(40, 24), dtype=np.uint8)
            img_id = f"{idx:05d}"
            images_map[img_id] = _encode_gray_jpeg(arr)
            labels_map[img_id] = cls_name
            idx += 1

    cfg_dir = tmp_dir / "Configuration"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ds_root = tmp_dir / "dataset" / "InfraredSolarModules"
    ext_root = ds_root / "extracted" / "InfraredSolarModules"
    img_dir = ext_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    meta_obj = {}
    for img_id, raw_bytes in images_map.items():
        fname = f"{img_id}.jpg"
        (img_dir / fname).write_bytes(raw_bytes)
        meta_obj[img_id] = {"image_filepath": f"images/{fname}", "anomaly_class": labels_map[img_id]}
    meta_bytes = json.dumps(meta_obj).encode("utf-8")
    (ext_root / "module_metadata.json").write_bytes(meta_bytes)
    arch = ds_root / "2020-02-14_InfraredSolarModules.zip"
    with zipfile.ZipFile(arch, "w") as zf:
        zf.writestr("InfraredSolarModules/module_metadata.json", meta_bytes)
        for img_id, raw_bytes in images_map.items():
            zf.writestr(f"InfraredSolarModules/images/{img_id}.jpg", raw_bytes)
    (ds_root / "README.md").write_text("temp", encoding="utf-8")
    (ds_root / "LICENSE").write_text("temp", encoding="utf-8")

    real_root = Path(__file__).resolve().parents[1]
    pipelines_yaml = (real_root / "Configuration" / "preprocessing_pipelines.yaml").read_text(encoding="utf-8")
    (cfg_dir / "preprocessing_pipelines.yaml").write_text(pipelines_yaml, encoding="utf-8")

    arch_sha = compute_file_sha256(arch)
    ann_sha = compute_file_sha256(ext_root / "module_metadata.json")
    normal_cnt = sum(1 for v in labels_map.values() if v == "No-Anomaly")
    anom_cnt = len(labels_map) - normal_cnt
    exp_counts = {c: sum(1 for v in labels_map.values() if v == c) for c in ALL_CLASSES}

    cfg_path = cfg_dir / "base_config.yaml"
    cfg_data = {
        "project_name": "TempPhase52",
        "current_phase": "5.2",
        "approved_phases": ["1", "2", "3", "4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "4.8", "4.9", "5.1", "5.2"],
        "dataset_acquisition": {
            "dataset_name": "InfraredSolarModules",
            "dataset_source": "Temp Fixture",
            "repository_url": "https://github.com/RaptorMaps/InfraredSolarModules",
            "dataset_root_path": "dataset/InfraredSolarModules",
            "archive_path": "dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip",
            "extracted_dataset_path": "dataset/InfraredSolarModules/extracted/InfraredSolarModules",
            "image_directory_path": "dataset/InfraredSolarModules/extracted/InfraredSolarModules/images",
            "annotation_file_path": "dataset/InfraredSolarModules/extracted/InfraredSolarModules/module_metadata.json",
            "expected_archive_sha256": arch_sha,
            "expected_dimensions": {"width": 24, "height": 40},
            "expected_channels": 1,
            "color_mode": "grayscale",
            "expected_image_format": "JPEG",
            "bit_depth": 8,
            "expected_dtype": "uint8",
            "expected_image_count": len(images_map),
            "expected_annotation_count": len(images_map),
            "expected_normal_count": normal_cnt,
            "expected_anomaly_count": anom_cnt,
            "expected_num_classes": 12,
            "class_taxonomy": ALL_CLASSES,
            "modality": "non-radiometric infrared imagery",
            "acquisition_provenance": "mixed UAV and manned aircraft",
            "acquisition_status": "local_existing_unverified",
            "read_only_original_policy": True,
        },
        "dataset_loading": {
            "dataset_version": "original_20000",
            "manifest_output_dir": "dataset/processed/manifests/original_20000",
            "label_mapping_version": "ism_12class_v1",
            "manifest_schema_version": "1.0.0",
            "verify_archive_members": True,
            "allow_incompatible_overwrite": False,
            "expected_class_counts": exp_counts,
            "known_limitations": ["Temp fixture"],
        },
        "dataset_inspection": {
            "enabled": True,
            "expected_dataset_version": "original_20000",
            "expected_archive_sha256": arch_sha,
            "expected_annotation_sha256": ann_sha,
            "expected_manifest_fingerprint": "0" * 64,
            "manifest_dir": "dataset/processed/manifests/original_20000",
            "inspection_output_dir": "dataset/processed/inspection/original_20000",
            "strict_integrity_verification": True,
            "random_seed": 42,
            "generate_eda_visualizations": False,
            "compute_spatial_statistics": True,
            "compute_ordering_analysis": True,
            "image_quality_thresholds": {"constant_std_eps": 1e-6},
            "pixel_statistics": {"percentiles": [50], "histogram_bins": 256, "progress_log_interval": 100},
            "visualization_settings": {"variability_samples_per_class": 1, "interclass_samples_per_class": 1, "figure_dpi": 72},
        },
        "exact_duplicate_detection": {
            "enabled": True,
            "expected_dataset_version": "original_20000",
            "input_manifest_dir": "dataset/processed/manifests/original_20000",
            "output_report_dir": "dataset/processed/duplicate_audit/original_20000/exact",
            "enable_binary_hash_grouping": True,
            "enable_pixel_hash_grouping": True,
            "verify_exact_bytes": True,
            "verify_exact_pixels": True,
            "group_id_strategy": "canonical_hash_prefix",
            "representative_preview_strategy": "lowest_numeric_image_id",
            "enable_conflict_analysis": True,
            "generate_visualizations": False,
            "strict_integrity_verification": True,
            "audit_only": True,
            "allow_sample_deletion": False,
            "allow_sample_exclusion": False,
            "allow_annotation_modification": False,
            "materialize_cleaned_dataset": False,
            "visualization_settings": {"random_seed": 42, "same_class_examples_limit": 4, "figure_dpi": 72},
        },
        "exact_duplicate_resolution": {
            "enabled": True,
            "expected_dataset_version": "original_20000",
            "expected_manifest_fingerprint": "0" * 64,
            "expected_duplicate_audit_fingerprint": "0" * 64,
            "input_manifest_dir": "dataset/processed/manifests/original_20000",
            "input_duplicate_audit_dir": "dataset/processed/duplicate_audit/original_20000/exact",
            "output_decision_dir": "dataset/processed/cleaning_decisions/original_20000/exact",
            "policy_version": "ism_exact_cleaning_shared_v1",
            "same_class_representative_strategy": "lowest_original_numeric_image_id",
            "cross_class_quarantine_policy": "exclude_all_to_ambiguity_manifest",
            "cross_binary_quarantine_policy": "exclude_all_to_ambiguity_manifest",
            "shared_benchmark_policy": True,
            "original_data_immutable": True,
            "generate_visualizations": False,
            "strict_integrity_verification": True,
            "allow_file_deletion": False,
            "allow_file_movement": False,
            "allow_label_modification": False,
            "allow_automatic_relabeling": False,
            "enable_near_duplicate_resolution": False,
            "materialize_cleaned_dataset": False,
            "enable_dataset_splitting": False,
            "enable_model_conflict_resolution": False,
            "visualization_settings": {"dpi": 72, "figure_style": "seaborn-v0_8-whitegrid"},
        },
        "near_duplicate_detection": {
            "enabled": True,
            "population_mode": "dual_original_and_eligible",
            "expected_dataset_version": "original_20000",
            "expected_manifest_fingerprint": "0" * 64,
            "expected_duplicate_audit_fingerprint": "0" * 64,
            "expected_cleaning_policy_fingerprint": "0" * 64,
            "input_manifest_dir": "dataset/processed/manifests/original_20000",
            "input_exact_audit_dir": "dataset/processed/duplicate_audit/original_20000/exact",
            "input_cleaning_decision_dir": "dataset/processed/cleaning_decisions/original_20000/exact",
            "output_audit_dir": "dataset/processed/duplicate_audit/original_20000/near",
            "search_method": "exhaustive_blocked_float64_gemm",
            "block_size": 64,
            "memory_budget_mb": 256,
            "max_rmse_threshold": 5.0,
            "rmse_thresholds": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
            "ssim_thresholds": [0.95, 0.97, 0.98, 0.99, 0.995, 0.999],
            "ssim_window_size": 7,
            "ssim_data_range": 255,
            "phash_thresholds": [0, 1, 2, 4, 6],
            "perceptual_hash_size": 8,
            "tier1_max_rmse": 2.0,
            "tier1_min_ssim": 0.98,
            "tier1_max_hash_dist": 2,
            "tier2_max_rmse": 2.5,
            "tier2_min_ssim": 0.95,
            "tier2_max_hash_dist": 6,
            "enable_transformation_audit": True,
            "transform_rmse_threshold": 2.0,
            "enable_threshold_sensitivity": True,
            "grouping_policy_version": "ism_near_grouping_candidate_v1",
            "primary_grouping_policy_name": "conservative_multisignal_v1",
            "group_id_strategy": "canonical_sorted_members_sha256",
            "execution_device": "cpu",
            "random_seed": 42,
            "generate_visualizations": False,
            "strict_integrity_verification": True,
            "allow_file_deletion": False,
            "allow_file_movement": False,
            "allow_sample_exclusion": False,
            "allow_label_modification": False,
            "allow_automatic_relabeling": False,
            "materialize_cleaned_dataset": False,
            "enable_dataset_splitting": False,
            "enable_model_conflict_resolution": False,
            "enable_training_or_inference": False,
            "visualization_settings": {"figure_dpi": 72, "figure_style": "seaborn-v0_8-whitegrid"},
        },
        "dataset_versioning": {
            "enabled": True,
            "source_dataset_version": "original_20000",
            "target_dataset_version": "clean_19972",
            "source_manifest_dir": "dataset/processed/manifests/original_20000",
            "source_exact_audit_dir": "dataset/processed/duplicate_audit/original_20000/exact",
            "source_cleaning_decision_dir": "dataset/processed/cleaning_decisions/original_20000/exact",
            "source_near_audit_dir": "dataset/processed/duplicate_audit/original_20000/near",
            "output_version_dir": "dataset/processed/clean_19972",
            "registry_path": "dataset/processed/dataset_version_registry.json",
            "expected_manifest_fingerprint": "0" * 64,
            "expected_exact_audit_fingerprint": "0" * 64,
            "expected_cleaning_policy_fingerprint": "0" * 64,
            "expected_near_audit_fingerprint": "0" * 64,
            "expected_candidate_grouping_fingerprint": "0" * 64,
            "approved_grouping_policy_name": "conservative_multisignal_v1",
            "grouping_policy_version": "ism_near_grouping_candidate_v1",
            "expected_eligible_count": len(images_map),
            "expected_excluded_count": 0,
            "expected_accepted_edge_count": 0,
            "strict_integrity_verification": True,
            "allow_incompatible_overwrite": False,
            "allow_physical_image_copying": False,
            "allow_file_deletion": False,
            "allow_label_modification": False,
            "allow_additional_exclusions": False,
            "allow_dataset_splitting": False,
        },
        "dataset_splitting": {
            "enabled": True,
            "split_version": "clean_19972_group_stratified_70_15_15_seed42_v1",
            "source_dataset_version": "clean_19972",
            "source_version_dir": "dataset/processed/clean_19972",
            "output_splits_root": "dataset/processed/splits",
            "output_split_dir": "dataset/processed/splits/clean_19972_group_stratified_70_15_15_seed42_v1",
            "expected_dataset_version_fingerprint": "verify_from_registry",
            "approved_grouping_policy_name": "conservative_multisignal_v1",
            "train_ratio": 0.70,
            "validation_ratio": 0.15,
            "test_ratio": 0.15,
            "stratification_tolerance": 0.05,
            "random_seed": 42,
            "cv_enabled": True,
            "cv_n_splits": 5,
            "cv_shuffle": True,
            "cv_random_seed": 42,
            "enforce_test_set_lock": True,
            "generate_visualizations": False,
            "strict_integrity_verification": True,
            "allow_incompatible_overwrite": False,
            "allow_physical_image_copying": False,
            "allow_preprocessing": False,
            "allow_training": False,
            "visualization_settings": {"figure_dpi": 72, "figure_style": "seaborn-v0_8-whitegrid"},
        },
        "dal_foundation": {
            "enabled": True,
            "reuse_verified_artifacts": True,
            "verify_environment": True,
            "output_verification_dir": "dataset/processed/foundation_verification",
            "strict_integrity_verification": True,
            "allow_preprocessing": False,
            "allow_feature_extraction": False,
            "allow_model_training": False,
        },
        "preprocessing": {
            "enabled": True,
            "active_pipeline": "P0",
            "dataset_version": "clean_19972",
            "split_version": "clean_19972_group_stratified_70_15_15_seed42_v1",
            "source_version_dir": "dataset/processed/clean_19972",
            "source_split_dir": "dataset/processed/splits/clean_19972_group_stratified_70_15_15_seed42_v1",
            "source_cv_dir": "dataset/processed/splits/clean_19972_group_stratified_70_15_15_seed42_v1/cross_validation",
            "output_preprocessing_root": "dataset/processed/preprocessing",
            "output_pipeline_dir": "dataset/processed/preprocessing/clean_19972/P0_raw_baseline",
            "pipelines_config_path": "Configuration/preprocessing_pipelines.yaml",
            "expected_dataset_version_fingerprint": "0" * 64,
            "expected_split_fingerprint": "0" * 64,
            "expected_cv_fingerprint": "0" * 64,
            "expected_foundation_fingerprint": "0" * 64,
            "input": {"width": 24, "height": 40, "channels": 1, "dtype": "uint8"},
            "raw_baseline": {
                "enabled": True,
                "output_dtype": "float32",
                "preserve_pixel_values": True,
                "preserve_resolution": True,
                "preserve_channels": True,
            },
            "normalization": {"enabled": False},
            "contrast_enhancement": {"enabled": False},
            "noise_reduction": {"enabled": False},
            "background_correction": {"enabled": False},
            "anomaly_region_extraction": {"enabled": False},
            "resizing": {"enabled": False},
            "augmentation": {"enabled": False},
            "partition_access": {"train": True, "validation": True, "test": False},
            "enforce_test_set_lock": True,
            "generate_visualizations": False,
            "strict_integrity_verification": True,
            "allow_incompatible_overwrite": False,
            "visualization_settings": {"figure_dpi": 72, "figure_style": "seaborn-v0_8-whitegrid"},
        },
        "normalization": {
            "enabled": True,
            "dataset_version": "clean_19972",
            "split_version": "clean_19972_group_stratified_70_15_15_seed42_v1",
            "source_version_dir": "dataset/processed/clean_19972",
            "source_split_dir": "dataset/processed/splits/clean_19972_group_stratified_70_15_15_seed42_v1",
            "source_cv_dir": "dataset/processed/splits/clean_19972_group_stratified_70_15_15_seed42_v1/cross_validation",
            "source_baseline_dir": "dataset/processed/preprocessing/clean_19972/P0_raw_baseline",
            "output_preprocessing_root": "dataset/processed/preprocessing",
            "comparison_output_dir": "dataset/processed/preprocessing/clean_19972/normalization_comparison",
            "pipelines_config_path": "Configuration/preprocessing_pipelines.yaml",
            "expected_dataset_version_fingerprint": "0" * 64,
            "expected_split_fingerprint": "0" * 64,
            "expected_cv_fingerprint": "0" * 64,
            "expected_foundation_fingerprint": "0" * 64,
            "expected_p0_pipeline_fingerprint": "0" * 64,
            "expected_p0_preprocessing_fingerprint": "0" * 64,
            "active_pipelines": [
                "N1_fixed_scale",
                "N2_image_minmax",
                "N3_image_zscore",
                "N4_global_zscore",
                "N5_global_robust",
                "N6_global_percentile",
                "N7_image_percentile",
            ],
            "input": {"width": 24, "height": 40, "channels": 1, "dtype": "uint8"},
            "output_dtype": "float32",
            "fixed_scale_divisor": 255.0,
            "epsilon": 1e-8,
            "std_ddof": 0,
            "percentile_low": 2.0,
            "percentile_high": 98.0,
            "quantile_interpolation": "linear",
            "constant_image_policy": "zero",
            "fit_cv_fold_states": True,
            "partition_access": {"train": True, "validation": True, "test": False},
            "contrast_enhancement": {"enabled": False},
            "noise_reduction": {"enabled": False},
            "background_correction": {"enabled": False},
            "anomaly_region_extraction": {"enabled": False},
            "resizing": {"enabled": False},
            "augmentation": {"enabled": False},
            "enforce_test_set_lock": True,
            "generate_visualizations": True,
            "strict_integrity_verification": True,
            "allow_incompatible_overwrite": False,
            "visualization_settings": {"figure_dpi": 72, "figure_style": "seaborn-v0_8-whitegrid"},
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    dal = DALCore(project_root=tmp_dir)
    load_res = dal.run_dataset_loading(config_path=cfg_path)
    cfg_data["dataset_inspection"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    audit_res = dal.run_exact_duplicate_detection(config_path=cfg_path)
    cfg_data["exact_duplicate_resolution"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_data["exact_duplicate_resolution"]["expected_duplicate_audit_fingerprint"] = audit_res.audit_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    res_out = dal.run_exact_duplicate_resolution(config_path=cfg_path)
    cfg_data["near_duplicate_detection"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_data["near_duplicate_detection"]["expected_duplicate_audit_fingerprint"] = audit_res.audit_fingerprint
    cfg_data["near_duplicate_detection"]["expected_cleaning_policy_fingerprint"] = res_out.policy_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    near_out = dal.run_near_duplicate_detection(config_path=cfg_path)
    edges_p = tmp_dir / "dataset" / "processed" / "duplicate_audit" / "original_20000" / "near" / "similarity_graph_edges.csv"
    with edges_p.open("r", encoding="utf-8", newline="") as handle:
        edge_count = len(list(csv.DictReader(handle)))
    cfg_data["dataset_versioning"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_data["dataset_versioning"]["expected_exact_audit_fingerprint"] = audit_res.audit_fingerprint
    cfg_data["dataset_versioning"]["expected_cleaning_policy_fingerprint"] = res_out.policy_fingerprint
    cfg_data["dataset_versioning"]["expected_near_audit_fingerprint"] = near_out.near_duplicate_audit_fingerprint
    cfg_data["dataset_versioning"]["expected_candidate_grouping_fingerprint"] = near_out.candidate_grouping_fingerprint
    cfg_data["dataset_versioning"]["expected_eligible_count"] = res_out.total_eligible_retained
    cfg_data["dataset_versioning"]["expected_excluded_count"] = res_out.total_excluded
    cfg_data["dataset_versioning"]["expected_accepted_edge_count"] = edge_count
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    fnd_res = dal.run_data_foundation(config_path=cfg_path)
    cfg_data["preprocessing"]["expected_dataset_version_fingerprint"] = fnd_res.dataset_version_fingerprint
    cfg_data["preprocessing"]["expected_split_fingerprint"] = fnd_res.split_fingerprint
    cfg_data["preprocessing"]["expected_cv_fingerprint"] = fnd_res.cv_fingerprint
    cfg_data["preprocessing"]["expected_foundation_fingerprint"] = fnd_res.foundation_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    p0_res = dal.run_preprocessing_baseline(config_path=cfg_path)
    cfg_data["normalization"]["expected_dataset_version_fingerprint"] = fnd_res.dataset_version_fingerprint
    cfg_data["normalization"]["expected_split_fingerprint"] = fnd_res.split_fingerprint
    cfg_data["normalization"]["expected_cv_fingerprint"] = fnd_res.cv_fingerprint
    cfg_data["normalization"]["expected_foundation_fingerprint"] = fnd_res.foundation_fingerprint
    cfg_data["normalization"]["expected_p0_pipeline_fingerprint"] = p0_res.pipeline_fingerprint
    cfg_data["normalization"]["expected_p0_preprocessing_fingerprint"] = p0_res.preprocessing_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    return tmp_dir, cfg_path, cfg_data


class TestPhase52NormalizationAlgorithms(unittest.TestCase):
    """Comprehensive mathematical, safeguard, integration & CLI tests for N1-N7."""

    def test_01_histogram_statistics_match_numpy_linear_exactly(self) -> None:
        rng = np.random.default_rng(11)
        batch = rng.integers(0, 256, size=(25, 40, 24), dtype=np.uint8)
        hist = compute_histogram_256(batch)
        mean_h, std_h, tot = histogram_mean_std(hist, ddof=0)
        self.assertEqual(tot, batch.size)
        self.assertAlmostEqual(mean_h, float(np.mean(batch.astype(np.float64))), places=10)
        self.assertAlmostEqual(std_h, float(np.std(batch.astype(np.float64), ddof=0)), places=10)
        for q in (2.0, 25.0, 50.0, 75.0, 98.0):
            hq = histogram_quantile(hist, q, interpolation="linear")
            nq = float(np.percentile(batch.astype(np.float64).ravel(), q, method="linear"))
            self.assertAlmostEqual(hq, nq, places=10)

    def test_02_all_seven_algorithms_math_constants_and_invertibility(self) -> None:
        rng = np.random.default_rng(22)
        batch = rng.integers(10, 245, size=(6, 40, 24), dtype=np.uint8)
        arr = batch[0].copy()
        orig_copy = arr.copy()
        const_arr = np.full((40, 24), 137, dtype=np.uint8)
        tok = FitScopeToken("outer_train_only", "f" * 64, 6, None, True, True, False)

        # N1 Fixed Range Scaling
        n1 = FixedRangeScalingOperation()
        o1 = n1.transform(arr)
        self.assertEqual(o1.dtype, np.float32)
        self.assertTrue(np.allclose(o1, arr.astype(np.float64) / 255.0, atol=1e-6))
        self.assertLess(np.max(np.abs(n1.inverse_transform(o1) - arr.astype(np.float32))), 1e-4)

        # N2 Per-Image MinMax + constant fallback
        n2 = PerImageMinMaxOperation()
        o2, m2 = n2.transform_with_meta(arr)
        self.assertGreaterEqual(float(o2.min()), 0.0)
        self.assertLessEqual(float(o2.max()), 1.0)
        self.assertLess(np.max(np.abs(n2.inverse_transform_with_meta(o2, m2) - arr.astype(np.float32))), 1e-3)
        o2c, m2c = n2.transform_with_meta(const_arr)
        self.assertTrue(m2c["fallback_triggered"])
        self.assertTrue(np.array_equal(o2c, np.zeros((40, 24), dtype=np.float32)))

        # N3 Per-Image Z-Score (negative values preserved) + constant fallback
        n3 = PerImageZScoreOperation()
        o3, m3 = n3.transform_with_meta(arr)
        self.assertLess(float(o3.min()), 0.0)
        self.assertAlmostEqual(float(np.mean(o3)), 0.0, places=5)
        self.assertAlmostEqual(float(np.std(o3, ddof=0)), 1.0, places=5)
        self.assertLess(np.max(np.abs(n3.inverse_transform_with_meta(o3, m3) - arr.astype(np.float32))), 1e-3)
        o3c, m3c = n3.transform_with_meta(const_arr)
        self.assertTrue(m3c["fallback_triggered"])
        self.assertTrue(np.array_equal(o3c, np.zeros((40, 24), dtype=np.float32)))

        # N4 Global Z-Score (unfitted blocked; fitted negative+positive preserved)
        n4 = GlobalZScoreOperation()
        with self.assertRaises(RuntimeError):
            n4.transform(arr)
        n4.fit(batch, fit_scope_token=tok)
        o4 = n4.transform(arr)
        self.assertLess(float(o4.min()), 0.0)
        self.assertLess(np.max(np.abs(n4.inverse_transform(o4) - arr.astype(np.float32))), 1e-3)

        # N5 Global Robust Scaling
        n5 = GlobalRobustScalingOperation()
        n5.fit(batch, fit_scope_token=tok)
        o5 = n5.transform(arr)
        self.assertLess(float(o5.min()), 0.0)
        self.assertLess(np.max(np.abs(n5.inverse_transform(o5) - arr.astype(np.float32))), 1e-3)

        # N6 Global Percentile [P2, P98] clipping recorded
        n6 = GlobalPercentileNormalizationOperation()
        n6.fit(batch, fit_scope_token=tok)
        o6, m6 = n6.transform_with_meta(arr)
        self.assertGreaterEqual(float(o6.min()), 0.0)
        self.assertLessEqual(float(o6.max()), 1.0)
        self.assertGreater(m6["clipped_pixels"], 0)

        # N7 Per-Image Percentile [P2, P98] clipping + constant fallback
        n7 = PerImagePercentileNormalizationOperation()
        o7, m7 = n7.transform_with_meta(arr)
        self.assertGreaterEqual(float(o7.min()), 0.0)
        self.assertLessEqual(float(o7.max()), 1.0)
        self.assertGreater(m7["clipped_pixels"], 0)
        o7c, m7c = n7.transform_with_meta(const_arr)
        self.assertTrue(m7c["fallback_triggered"])
        self.assertTrue(np.array_equal(o7c, np.zeros((40, 24), dtype=np.float32)))

        # Input immutability + invalid inputs rejected
        self.assertTrue(np.array_equal(arr, orig_copy))
        for bad in (np.zeros((40, 24, 3), dtype=np.uint8), np.zeros((20, 20), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                n1.transform(bad)

    def test_03_phase_guard_and_forbidden_config_locks(self) -> None:
        assert_phase_approved("5.2")
        assert_phase_approved("5.3")
        assert_phase_approved("5.4")
        for locked in ("4", 4, "5", "6", "7", "8", "9", "10", "11", "12", "13"):
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked)

        with tempfile.TemporaryDirectory() as tmp:
            ws_root, cfg_path, cfg_data = _create_temp_phase52_workspace(Path(tmp))
            for locked_blk in (
                "contrast_enhancement",
                "noise_reduction",
                "background_correction",
                "anomaly_region_extraction",
                "resizing",
                "augmentation",
            ):
                bad = yaml.safe_load(yaml.safe_dump(cfg_data))
                bad["normalization"][locked_blk]["enabled"] = True
                bp = ws_root / "Configuration" / f"bad_{locked_blk}.yaml"
                bp.write_text(yaml.safe_dump(bad, sort_keys=False), encoding="utf-8")
                with self.assertRaises(ConfigurationError):
                    ConfigurationValidator(ws_root).load_normalization_config(bp)

            bad_t = yaml.safe_load(yaml.safe_dump(cfg_data))
            bad_t["normalization"]["partition_access"]["test"] = True
            btp = ws_root / "Configuration" / "bad_test.yaml"
            btp.write_text(yaml.safe_dump(bad_t, sort_keys=False), encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                ConfigurationValidator(ws_root).load_normalization_config(btp)

    def test_04_end_to_end_seven_pipelines_state_counts_determinism_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_root, cfg_path, _ = _create_temp_phase52_workspace(Path(tmp))
            dal = DALCore(project_root=ws_root)
            res1 = dal.run_normalization(config_path=cfg_path)
            self.assertEqual(res1.status, "COMPLETED_AND_VERIFIED")
            self.assertEqual(res1.test_images_accessed, 0)
            self.assertEqual(res1.total_stateful_artifacts, 18)
            self.assertEqual(len(res1.pipeline_results), 7)
            self.assertEqual(len(res1.generated_visualizations), 12)
            self.assertEqual(len(res1.comparison_artifacts), 8)

            for r in res1.pipeline_results:
                self.assertEqual(r.test_images_accessed, 0)
                self.assertEqual(r.invalid_outputs_count, 0)
                self.assertEqual(len(r.generated_artifacts), 13)
                self.assertTrue((Path(r.output_dir) / 'artifact_checksums.json').is_file())
                pdir = Path(r.output_dir)
                self.assertFalse((pdir / "test_manifest.csv").exists())
                self.assertEqual(list(pdir.rglob("*.jpg")), [])
                if r.requires_fitting:
                    self.assertEqual(r.fitted_states_count, 6)
                else:
                    self.assertEqual(r.fitted_states_count, 0)

            # Reproducibility on repeat run
            res2 = dal.run_normalization(config_path=cfg_path)
            self.assertEqual(res1.comparison_fingerprint, res2.comparison_fingerprint)
            self.assertEqual(res2.total_image_transformations, 0)
            self.assertEqual(res2.reused_pipeline_count, 7)
            self.assertEqual(res1.total_transformation_coverage, res2.total_transformation_coverage)

            # Single-pipeline CLI check & P0 backward compatibility check
            rc_single = RUN.main([
                "--mode", "preprocess-normalization",
                "--pipeline", "N4_global_zscore",
                "--config", str(cfg_path),
                "--project-root", str(ws_root),
            ])
            self.assertEqual(rc_single, 0)

            # P0 CLI remains operational without modifying the baseline definition.
            self.assertEqual(RUN.main([
                '--mode', 'preprocess-baseline', '--config', str(cfg_path),
                '--project-root', str(ws_root),
            ]), 0)

            # Changed persisted output hashes cannot be silently trusted or overwritten.
            manifest = Path(res1.pipeline_results[0].output_dir) / 'train_manifest.csv'
            original_manifest = manifest.read_bytes()
            manifest.write_bytes(original_manifest + b'corrupt\n')
            try:
                with self.assertRaises(RuntimeError):
                    dal.run_normalization(config_path=cfg_path, target_pipelines=['N1_fixed_scale'])
            finally:
                manifest.write_bytes(original_manifest)

            # A partially persisted compatible bundle is repaired from native inputs;
            # its restored output digest must equal the previous canonical digest.
            summary_path = Path(res1.pipeline_results[0].output_dir) / 'normalization_summary.json'
            summary_path.unlink()
            repaired = dal.run_normalization(config_path=cfg_path, target_pipelines=['N1_fixed_scale'])
            self.assertEqual(repaired.pipeline_results[0].preprocessing_fingerprint,
                             res1.pipeline_results[0].preprocessing_fingerprint)
            self.assertGreater(repaired.total_image_transformations, 0)

            # Overwrite guard check on fitted state
            fstate_p = (
                ws_root / "dataset" / "processed" / "preprocessing" / "clean_19972"
                / "N4_global_zscore" / "fitted_states" / "outer_train.json"
            )
            obj = json.loads(fstate_p.read_text(encoding="utf-8"))
            obj["fitted_state_fingerprint"] = "a" * 64
            fstate_p.write_text(json.dumps(obj), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                dal.run_normalization(config_path=cfg_path, target_pipelines=["N4_global_zscore"])
