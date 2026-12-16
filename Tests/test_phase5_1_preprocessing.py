"""Phase 5.1 Comprehensive Unit & Integration Tests for Raw Baseline P0 & Fit Safeguards."""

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
import DAL.Data_Preprocessing.Anomaly_Region_Extraction as Anomaly_Region_Extraction
import DAL.Data_Preprocessing.Background_Correction as Background_Correction
import DAL.Data_Preprocessing.Contrast_Enhancement as Contrast_Enhancement
import DAL.Data_Preprocessing.Noise_Reduction as Noise_Reduction
import DAL.Data_Preprocessing.Resolution_Transformation as Resolution_Transformation
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import (
    PartitionAwareLoader,
)
from DAL.Data_Preprocessing.Raw_Baseline.dtype_conversion import (
    Float32RepresentationOperation,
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


def _create_temp_phase51_workspace(tmp_dir: Path) -> tuple[Path, Path, dict]:
    """Create isolated workspace executing 4.2->4.9, then wire verified Phase 5.1 config."""
    rng = np.random.default_rng(501)
    images_map: dict[str, bytes] = {}
    labels_map: dict[str, str] = {}
    idx = 0
    for c_idx, cls_name in enumerate(ALL_CLASSES):
        for _ in range(30):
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

    # Copy reconciled pipelines YAML into isolated workspace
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
        "project_name": "TempPhase51",
        "current_phase": "5.1",
        "approved_phases": ["1", "2", "3", "4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "4.8", "4.9", "5.1"],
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
    return tmp_dir, cfg_path, cfg_data


class TestPhase51PreprocessingFoundation(unittest.TestCase):
    """Comprehensive verification of Phase 5.1 P0 baseline, safeguards, DALCore, and CLI."""

    def test_01_phase_guards_and_locked_future_subpackages(self) -> None:
        assert_phase_approved("5.1")
        assert_phase_approved("5.2")
        assert_phase_approved("5.3")
        assert_phase_approved("5.4")
        for locked in ("4", 4, "5", "6", "7", "8", "9", "10", "11", "12", "13"):
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked)

        for mod in (
            Background_Correction,
            Anomaly_Region_Extraction,
            Resolution_Transformation,
        ):
            with self.assertRaises(NotImplementedError):
                mod.execute_locked_placeholder()

        # Future CLI execution stages must stay locked
        self.assertEqual(RUN.main(["--mode", "prepare-data"]), 2)
        self.assertEqual(RUN.main(["--mode", "extract-features"]), 2)
        self.assertEqual(RUN.main(["--mode", "experiment"]), 2)

        # Reject any division/scaling != 1.0 in P0 Float32RepresentationOperation
        with self.assertRaises(ValueError):
            Float32RepresentationOperation(params={"scale": 255.0})

    def test_02_visualization_ast_decoupled_from_dal(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for py_file in (root / "Visualization").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("DAL"), f"{py_file} imports {node.module}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("DAL"), f"{py_file} imports {alias.name}")

    def test_03_forbidden_config_flags_and_fit_scope_safeguards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_root, cfg_path, cfg_data = _create_temp_phase51_workspace(Path(tmp))

            # Reject every locked preprocessing section or test access
            for locked_blk in (
                "normalization",
                "contrast_enhancement",
                "noise_reduction",
                "background_correction",
                "anomaly_region_extraction",
                "resizing",
                "augmentation",
            ):
                bad = yaml.safe_load(yaml.safe_dump(cfg_data))
                bad["preprocessing"][locked_blk]["enabled"] = True
                bp = ws_root / "Configuration" / f"bad_{locked_blk}.yaml"
                bp.write_text(yaml.safe_dump(bad, sort_keys=False), encoding="utf-8")
                with self.assertRaises(ConfigurationError):
                    ConfigurationValidator(ws_root).load_preprocessing_config(bp)

            bad_test = yaml.safe_load(yaml.safe_dump(cfg_data))
            bad_test["preprocessing"]["partition_access"]["test"] = True
            btp = ws_root / "Configuration" / "bad_test_access.yaml"
            btp.write_text(yaml.safe_dump(bad_test, sort_keys=False), encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                ConfigurationValidator(ws_root).load_preprocessing_config(btp)

            # Verify PartitionAwareLoader rejects test partition loading while train/val work
            val_loader = PartitionAwareLoader(
                acq_config=ConfigurationValidator(ws_root).load_acquisition_config(cfg_path),
                pre_config=ConfigurationValidator(ws_root).load_preprocessing_config(cfg_path),
            )
            bundle = val_loader.validate_and_load_manifests()
            with self.assertRaises(PermissionError):
                list(val_loader.iter_partition_samples("test"))

            # Verify FitScopeGuard isolation for outer train vs val/test vs CV folds
            guard = FitScopeGuard(
                train_sample_ids=[r.original_sample_id for r in bundle.train_refs],
                validation_sample_ids=[r.original_sample_id for r in bundle.validation_refs],
                test_sample_ids=bundle.test_sample_ids,
                cv_fold_train_ids=bundle.cv_fold_train_ids,
                cv_fold_val_ids=bundle.cv_fold_val_ids,
            )
            outer_tok = guard.authorize_outer_train_fit([r.original_sample_id for r in bundle.train_refs])
            self.assertEqual(outer_tok.fit_scope, "outer_train_only")
            with self.assertRaises(PermissionError):
                guard.authorize_outer_train_fit([bundle.validation_refs[0].original_sample_id])
            with self.assertRaises(PermissionError):
                guard.authorize_outer_train_fit([bundle.test_sample_ids[0]])
            cv_tok = guard.authorize_cv_fold_fit(1, bundle.cv_fold_train_ids[1])
            self.assertEqual(cv_tok.cv_fold_id, 1)
            with self.assertRaises(PermissionError):
                guard.authorize_cv_fold_fit(1, [sorted(bundle.cv_fold_val_ids[1])[0]])
            with self.assertRaises(PermissionError):
                guard.assert_token_valid_for_cv_fold(outer_tok, fold_id=1)

    def test_04_end_to_end_p0_baseline_determinism_cli_and_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_root, cfg_path, cfg_data = _create_temp_phase51_workspace(Path(tmp))
            dal = DALCore(project_root=ws_root)
            res1 = dal.run_preprocessing_baseline(config_path=cfg_path)
            self.assertEqual(res1.status, "COMPLETED_AND_VERIFIED")
            self.assertEqual(res1.test_images_accessed_for_preprocessing, 0)
            self.assertEqual(res1.max_observed_mae, 0.0)
            self.assertEqual(res1.max_observed_rmse, 0.0)
            self.assertEqual(res1.max_observed_abs_diff, 0.0)
            self.assertEqual(res1.min_pixel_equality_ratio, 1.0)
            self.assertEqual(res1.invalid_samples_count, 0)
            self.assertTrue(res1.test_lock_verified)
            self.assertTrue(res1.fit_scope_verified)
            self.assertEqual(len(res1.generated_artifacts), 11)
            self.assertEqual(len(res1.generated_visualizations), 5)

            out_dir = Path(res1.output_dir)
            # Zero copied physical JPEGs and zero test manifests anywhere in preprocessing outputs
            self.assertEqual(list(out_dir.rglob("*.jpg")), [])
            self.assertFalse((out_dir / "test_manifest.csv").exists())

            # Determinism across repeated runs & CLI execution
            res2 = dal.run_preprocessing_baseline(config_path=cfg_path)
            self.assertEqual(res1.preprocessing_fingerprint, res2.preprocessing_fingerprint)
            self.assertEqual(res1.pipeline_fingerprint, res2.pipeline_fingerprint)

            rc = RUN.main([
                "--mode", "preprocess-baseline",
                "--config", str(cfg_path),
                "--project-root", str(ws_root),
            ])
            self.assertEqual(rc, 0)

            # Mutate preprocessing_metadata.json -> incompatible overwrite guard triggers cleanly
            meta_p = out_dir / "preprocessing_metadata.json"
            meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
            meta_obj["preprocessing_fingerprint"] = "f" * 64
            meta_p.write_text(json.dumps(meta_obj), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                dal.run_preprocessing_baseline(config_path=cfg_path)

            # Original archive checksum remains unchanged
            orig_arch = ws_root / "dataset" / "InfraredSolarModules" / "2020-02-14_InfraredSolarModules.zip"
            self.assertEqual(
                compute_file_sha256(orig_arch),
                cfg_data["dataset_acquisition"]["expected_archive_sha256"],
            )
