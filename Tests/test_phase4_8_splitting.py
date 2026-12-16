"""Phase 4.8 Unit & Integration Tests for Leakage-Aware Splitting, 5-Fold Train CV, and TestSetLock."""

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
from DAL.Data_Splitting.test_set_guard import FORBIDDEN_TEST_OPERATIONS, assert_test_set_protected
from DAL.dal_core import DALCore
import RUN
from Utilities.hashing import compute_file_sha256
from Utilities.phase_guard import PhaseLockError

ALL_CLASSES = [
    "Cell", "Cell-Multi", "Cracking", "Hot-Spot",
    "Hot-Spot-Multi", "Shadowing", "Diode", "Diode-Multi",
    "Vegetation", "Soiling", "Offline-Module", "No-Anomaly",
]


def _encode_gray_jpeg(arr: np.ndarray, quality: int = 100) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _build_synthetic_splitting_dataset() -> tuple[dict[str, bytes], dict[str, str]]:
    """Build 12-class synthetic dataset (>=8 clean/class so 70/15/15 + 5-fold CV populate every class)."""
    rng = np.random.default_rng(202)
    images: dict[str, bytes] = {}
    labels: dict[str, str] = {}
    idx = 0
    for c_idx, cls_name in enumerate(ALL_CLASSES):
        for k in range(30):
            arr = rng.integers(10 + c_idx * 4, 245, size=(40, 24), dtype=np.uint8)
            img_id = f"{idx:05d}"
            images[img_id] = _encode_gray_jpeg(arr)
            labels[img_id] = cls_name
            idx += 1
            if c_idx == 0 and k == 0:
                # Near-duplicate Tier-1 mixed-label pair -> must stay atomic in one split & fold
                arr_nd = np.clip(arr.astype(np.int16) + 1, 0, 255).astype(np.uint8)
                nd_id = f"{idx:05d}"
                images[nd_id] = _encode_gray_jpeg(arr_nd)
                labels[nd_id] = "No-Anomaly"
                idx += 1

    # Add 1 exact same-class duplicate of 00000 -> excluded
    images[f"{idx:05d}"] = images["00000"]
    labels[f"{idx:05d}"] = labels["00000"]
    idx += 1
    # Add 1 exact cross-class conflicting duplicate of 00010 -> both excluded
    images[f"{idx:05d}"] = images["00010"]
    labels[f"{idx:05d}"] = "No-Anomaly" if labels["00010"] != "No-Anomaly" else "Cell"
    return images, labels


def _create_temp_phase48_workspace(tmp_dir: Path) -> tuple[Path, Path, dict]:
    images_map, labels_map = _build_synthetic_splitting_dataset()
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

    arch_sha = compute_file_sha256(arch)
    ann_sha = compute_file_sha256(ext_root / "module_metadata.json")
    normal_cnt = sum(1 for v in labels_map.values() if v == "No-Anomaly")
    anom_cnt = len(labels_map) - normal_cnt
    exp_counts: dict[str, int] = {}
    for v in labels_map.values():
        exp_counts[v] = exp_counts.get(v, 0) + 1

    cfg_path = cfg_dir / "base_config.yaml"
    cfg_data = {
        "project_name": "TempPhase48",
        "current_phase": "4.8",
        "approved_phases": ["1", "2", "3", "4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "4.8"],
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
            "compute_spatial_statistics": False,
            "compute_ordering_analysis": False,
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
            "expected_eligible_count": len(images_map) - 3,
            "expected_excluded_count": 3,
            "expected_accepted_edge_count": 1,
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
            "generate_visualizations": True,
            "strict_integrity_verification": True,
            "allow_incompatible_overwrite": False,
            "allow_physical_image_copying": False,
            "allow_preprocessing": False,
            "allow_training": False,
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
    ver_out = dal.run_dataset_versioning(config_path=cfg_path)
    cfg_data["dataset_splitting"]["expected_dataset_version_fingerprint"] = ver_out.dataset_version_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    return tmp_dir, cfg_path, cfg_data


class TestPhase48DatasetSplitting(unittest.TestCase):
    """Verify leakage-aware outer split, 5-fold train-only CV, TestSetLock, and visualizations."""

    def test_01_forbidden_splitting_flags_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_root, cfg_path, cfg_data = _create_temp_phase48_workspace(Path(tmp))
            for flag in ("allow_physical_image_copying", "allow_preprocessing", "allow_training"):
                bad = yaml.safe_load(yaml.safe_dump(cfg_data))
                bad["dataset_splitting"][flag] = True
                bad_path = ws_root / "Configuration" / f"bad_{flag}.yaml"
                bad_path.write_text(yaml.safe_dump(bad, sort_keys=False), encoding="utf-8")
                with self.assertRaises(ConfigurationError):
                    ConfigurationValidator(ws_root).load_dataset_splitting_config(bad_path)

    def test_02_test_set_lock_blocks_fitting_and_hpo(self) -> None:
        for op in FORBIDDEN_TEST_OPERATIONS:
            with self.assertRaises(PermissionError):
                assert_test_set_protected(
                    op,
                    candidate_sample_ids=["ISM_00001"],
                    test_sample_ids=["ISM_00001"],
                )
        with self.assertRaises(PhaseLockError):
            assert_test_set_protected("final_test_evaluation")

    def test_03_visualization_decoupling_from_dal(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for py_file in (root / "Visualization").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("DAL"), f"{py_file} imports {node.module}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("DAL"), f"{py_file} imports {alias.name}")

    def test_04_end_to_end_splitting_zero_leakage_cv_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_root, cfg_path, _ = _create_temp_phase48_workspace(Path(tmp))
            dal = DALCore(project_root=ws_root)
            res1 = dal.run_dataset_splitting(config_path=cfg_path)
            self.assertEqual(res1.status, "COMPLETED")
            self.assertTrue(res1.leakage_validation.passed)
            self.assertTrue(res1.leakage_validation.zero_group_overlap)
            self.assertTrue(res1.leakage_validation.zero_file_sha256_overlap)
            self.assertTrue(res1.leakage_validation.zero_pixel_sha256_overlap)
            self.assertTrue(res1.leakage_validation.zero_excluded_in_splits)
            self.assertTrue(res1.cv_validation.passed)
            self.assertTrue(res1.cv_validation.zero_outer_val_in_cv)
            self.assertTrue(res1.cv_validation.zero_outer_test_in_cv)
            self.assertTrue(res1.cv_validation.zero_group_overlap_across_folds)
            self.assertTrue(res1.test_set_lock.locked)
            self.assertEqual(len(res1.generated_visualizations), 10)

            split_dir = Path(res1.output_dir)
            self.assertTrue((split_dir / "test_set_lock.json").is_file())
            self.assertTrue((split_dir / "cross_validation" / "cv_fold_assignments.csv").is_file())
            self.assertEqual(
                [p for p in split_dir.rglob("*.jpg")],
                [],
            )

            # Repeat -> identical fingerprints
            res2 = dal.run_dataset_splitting(config_path=cfg_path)
            self.assertEqual(res1.split_fingerprint, res2.split_fingerprint)
            self.assertEqual(res1.cv_fingerprint, res2.cv_fingerprint)

            # CLI split-dataset smoke check
            rc = RUN.main(["--mode", "split-dataset", "--config", str(cfg_path), "--project-root", str(ws_root)])
            self.assertEqual(rc, 0)
