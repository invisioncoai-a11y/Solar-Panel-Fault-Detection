"""Phase 4.5 Unit & Integration Tests for Deterministic Exact Duplicate Resolution & Conflict Quarantine."""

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
from Contracts.dataset_contracts import DatasetSampleRecord, UnifiedExactDuplicateGroup
from DAL.Data_Cleaning.Label_Conflict_Handling.representative_selector import (
    select_deterministic_representative,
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


def _encode_gray_jpeg(arr: np.ndarray, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _create_temp_phase45_workspace(
    tmp_dir: Path,
    images_map: dict[str, bytes],
    labels_map: dict[str, str],
) -> tuple[Path, Path]:
    """Create isolated workspace, execute Phase 4.2 + 4.4, and wire verified Phase 4.5 config."""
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
        "project_name": "TempPhase45",
        "current_phase": "4.5",
        "approved_phases": ["1", "2", "3", "4.1", "4.2", "4.3", "4.4", "4.5"],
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
            "cross_class_quarantine_policy": "exclude_all_group_members_shared_benchmark",
            "cross_binary_quarantine_policy": "exclude_all_group_members_shared_benchmark",
            "shared_benchmark_policy": True,
            "original_data_immutable": True,
            "generate_visualizations": True,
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
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    dal = DALCore(project_root=tmp_dir)
    load_res = dal.run_dataset_loading(config_path=cfg_path)
    if load_res.status != "COMPLETED_AND_VERIFIED":
        raise RuntimeError(f"Temp fixture loading failed: {load_res.errors}")

    cfg_data["dataset_inspection"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    audit_res = dal.run_exact_duplicate_detection(config_path=cfg_path)
    if audit_res.status != "COMPLETED_AND_VERIFIED":
        raise RuntimeError(f"Temp fixture Phase 4.4 audit failed: {audit_res.errors}")

    cfg_data["exact_duplicate_resolution"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_data["exact_duplicate_resolution"]["expected_duplicate_audit_fingerprint"] = audit_res.audit_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    return tmp_dir, cfg_path


def _build_synthetic_all_categories_dataset() -> tuple[dict[str, bytes], dict[str, str]]:
    """Build synthetic JPEG dataset containing all 12 classes plus Category A, B, and C duplicates."""
    images_map: dict[str, bytes] = {}
    labels_map: dict[str, str] = {}

    # 12 baseline distinct images covering all classes (IDs 1000..1011)
    for idx, cls_name in enumerate(ALL_CLASSES):
        val = 10 + idx * 18
        arr = np.full((40, 24), val, dtype=np.uint8)
        arr[0, 0] = (val + 5) % 255
        img_id = str(1000 + idx)
        images_map[img_id] = _encode_gray_jpeg(arr)
        labels_map[img_id] = cls_name

    # Category A pair: lexicographic trap ("10" < "2" lexicographically, but numeric 2 < 10!)
    arr_a1 = np.full((40, 24), 44, dtype=np.uint8)
    arr_a1[5:12, 5:12] = 220
    bytes_a1 = _encode_gray_jpeg(arr_a1)
    images_map["10"] = bytes_a1
    labels_map["10"] = "Cell"
    images_map["2"] = bytes_a1
    labels_map["2"] = "Cell"

    # Category A 3-member group: numeric IDs 100, 30, 5 -> retains 5, excludes 30 and 100
    arr_a2 = np.full((40, 24), 77, dtype=np.uint8)
    arr_a2[10:20, 4:10] = 240
    bytes_a2 = _encode_gray_jpeg(arr_a2)
    for iid in ("100", "30", "5"):
        images_map[iid] = bytes_a2
        labels_map[iid] = "Hot-Spot"

    # Category B pair: cross-class same-binary (both Anomaly) -> quarantine both
    arr_b = np.full((40, 24), 95, dtype=np.uint8)
    arr_b[15:25, 10:15] = 210
    bytes_b = _encode_gray_jpeg(arr_b)
    images_map["200"] = bytes_b
    labels_map["200"] = "Cracking"
    images_map["201"] = bytes_b
    labels_map["201"] = "Diode"

    # Category C pair: cross-class cross-binary (No-Anomaly vs Soiling) -> quarantine both
    arr_c = np.full((40, 24), 130, dtype=np.uint8)
    arr_c[20:30, 8:14] = 250
    bytes_c = _encode_gray_jpeg(arr_c)
    images_map["300"] = bytes_c
    labels_map["300"] = "No-Anomaly"
    images_map["301"] = bytes_c
    labels_map["301"] = "Soiling"

    # Total samples: 12 + 2 + 3 + 2 + 2 = 21
    return images_map, labels_map


class TestPhase45ExactDuplicateResolution(unittest.TestCase):
    """Comprehensive verification suite for Phase 4.5."""

    def test_01_config_validation_and_forbidden_flags(self) -> None:
        assert_phase_approved("4.5")
        assert_phase_approved("4.9")
        for locked in ["4", "5", "6", "13"]:
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked)

        images_map, labels_map = _build_synthetic_all_categories_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _create_temp_phase45_workspace(Path(tmp), images_map, labels_map)
            validator = ConfigurationValidator(project_root=root)
            cfg = validator.load_exact_resolution_config(cfg_path)
            self.assertEqual(cfg.policy_version, "ism_exact_cleaning_shared_v1")
            self.assertTrue(cfg.shared_benchmark_policy)

            base_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            forbidden_flags = [
                "allow_file_deletion",
                "allow_file_movement",
                "allow_label_modification",
                "allow_automatic_relabeling",
                "enable_near_duplicate_resolution",
                "materialize_cleaned_dataset",
                "enable_dataset_splitting",
                "enable_model_conflict_resolution",
            ]
            for flag in forbidden_flags:
                bad_yaml = json.loads(json.dumps(base_yaml))
                bad_yaml["exact_duplicate_resolution"][flag] = True
                bad_cfg = root / f"bad_{flag}.yaml"
                bad_cfg.write_text(yaml.safe_dump(bad_yaml), encoding="utf-8")
                with self.assertRaises(ConfigurationError):
                    validator.load_exact_resolution_config(bad_cfg)

            bad_strat = json.loads(json.dumps(base_yaml))
            bad_strat["exact_duplicate_resolution"]["same_class_representative_strategy"] = "highest_id"
            bad_strat_path = root / "bad_strat.yaml"
            bad_strat_path.write_text(yaml.safe_dump(bad_strat), encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                validator.load_exact_resolution_config(bad_strat_path)

    def test_02_deterministic_representative_selector_order_independence(self) -> None:
        def _rec(iid: str) -> DatasetSampleRecord:
            return DatasetSampleRecord(
                sample_id=f"ISM_{int(iid):05d}",
                original_image_id=iid,
                relative_image_path=f"images/{iid}.jpg",
                original_class_name="Cell",
                multiclass_label_id=0,
                binary_label_id=1,
                width=24,
                height=40,
                channels=1,
                color_mode="grayscale",
                image_format="JPEG",
                dtype="uint8",
                bit_depth=8,
                min_pixel_value=0,
                max_pixel_value=255,
                file_size_bytes=500,
                file_sha256="a" * 64,
                pixel_sha256="b" * 64,
                image_valid=True,
                annotation_valid=True,
            )

        s_by_id = {f"ISM_{int(i):05d}": _rec(i) for i in ("100", "2", "10")}
        # Input order intentionally scrambled: 100, 10, 2 (lowest lexicographic is "10", numeric is "2")
        grp1 = UnifiedExactDuplicateGroup(
            unified_group_id="EDG_test",
            relationship_type="binary_and_pixel",
            member_count=3,
            pair_count=3,
            excess_copy_count=2,
            sample_ids=["ISM_00100", "ISM_00010", "ISM_00002"],
            original_image_ids=["100", "10", "2"],
            relative_image_paths=["images/100.jpg", "images/10.jpg", "images/2.jpg"],
            original_class_labels=["Cell", "Cell", "Cell"],
            multiclass_label_ids=[0, 0, 0],
            binary_label_ids=[1, 1, 1],
            binary_group_id="BIN_0001",
            pixel_group_id="PIX_0001",
            file_sha256_values=["a" * 64],
            pixel_sha256_values=["b" * 64],
            distinct_multiclass_label_count=1,
            distinct_binary_label_count=1,
            multiclass_consistent=True,
            binary_consistent=True,
            conflict_category="Category_A_Same_Class",
            affected_tasks="none",
            evaluation_risk="redundant",
            verification_status="VERIFIED_EXACT_MATCH",
        )
        grp2 = UnifiedExactDuplicateGroup(**{
            **grp1.__dict__,
            "sample_ids": ["ISM_00002", "ISM_00100", "ISM_00010"],
            "original_image_ids": ["2", "100", "10"],
        })

        res1 = select_deterministic_representative(grp1, s_by_id)
        res2 = select_deterministic_representative(grp2, s_by_id)
        self.assertEqual(res1.representative_image_id, "2")
        self.assertEqual(res1.excluded_image_ids, ["10", "100"])
        self.assertEqual(res1, res2)

        with self.assertRaises(ValueError):
            select_deterministic_representative(grp1, s_by_id, selection_strategy="random")

    def test_03_end_to_end_resolution_all_categories_determinism_and_immutability(self) -> None:
        images_map, labels_map = _build_synthetic_all_categories_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _create_temp_phase45_workspace(Path(tmp), images_map, labels_map)

            arch_file = root / "dataset" / "InfraredSolarModules" / "2020-02-14_InfraredSolarModules.zip"
            meta_file = root / "dataset" / "InfraredSolarModules" / "extracted" / "InfraredSolarModules" / "module_metadata.json"
            manifest_csv = root / "dataset" / "processed" / "manifests" / "original_20000" / "dataset_manifest.csv"
            audit_summary = root / "dataset" / "processed" / "duplicate_audit" / "original_20000" / "exact" / "exact_duplicate_summary.json"

            pre_hashes = {
                str(p): compute_file_sha256(p)
                for p in (arch_file, meta_file, manifest_csv, audit_summary)
            }

            dal = DALCore(project_root=root)
            res1 = dal.run_exact_duplicate_resolution(config_path=cfg_path)
            self.assertEqual(res1.status, "COMPLETED")
            self.assertEqual(res1.errors, [])
            self.assertEqual(res1.original_samples, 21)
            self.assertEqual(res1.exact_duplicate_groups_processed, 4)
            self.assertEqual(res1.unaffected_retained, 12)
            self.assertEqual(res1.same_class_representatives_retained, 2)
            self.assertEqual(res1.redundant_exact_copies_excluded, 3)
            self.assertEqual(res1.cross_class_conflict_quarantined, 2)
            self.assertEqual(res1.cross_binary_conflict_quarantined, 2)
            self.assertEqual(res1.total_eligible_retained, 14)
            self.assertEqual(res1.total_excluded, 7)
            self.assertEqual(res1.remaining_verified_exact_duplicates, 0)
            self.assertTrue(res1.policy_validation.passed)
            self.assertEqual(len(res1.generated_artifacts), 14)
            self.assertEqual(len(res1.generated_visualizations), 8)

            for p_str in res1.generated_artifacts + res1.generated_visualizations:
                self.assertTrue(Path(p_str).is_file(), f"Missing generated file: {p_str}")

            # Verify exact sample outcomes
            out_dir = Path(res1.output_dir)
            with (out_dir / "eligible_samples_manifest.csv").open("r", encoding="utf-8", newline="") as f:
                eligible_rows = list(csv.DictReader(f))
            with (out_dir / "excluded_samples_manifest.csv").open("r", encoding="utf-8", newline="") as f:
                excluded_rows = list(csv.DictReader(f))
            with (out_dir / "ambiguous_annotations_quarantine.csv").open("r", encoding="utf-8", newline="") as f:
                ambig_rows = list(csv.DictReader(f))

            eligible_ids = {r["original_image_id"] for r in eligible_rows}
            excluded_ids = {r["original_image_id"] for r in excluded_rows}
            self.assertEqual(len(eligible_ids & excluded_ids), 0)
            self.assertEqual(len(eligible_ids | excluded_ids), 21)
            self.assertIn("2", eligible_ids)
            self.assertNotIn("10", eligible_ids)
            self.assertIn("5", eligible_ids)
            self.assertNotIn("30", eligible_ids)
            self.assertNotIn("100", eligible_ids)
            for cid in ("200", "201", "300", "301"):
                self.assertIn(cid, excluded_ids)
                self.assertNotIn(cid, eligible_ids)

            self.assertEqual(len(ambig_rows), 4)
            self.assertTrue(all(r["semantic_resolution_status"] == "UNRESOLVED_ORIGINAL_LABEL_CONFLICT" for r in ambig_rows))

            # Repeat run: identical deterministic policy_fingerprint
            res2 = dal.run_exact_duplicate_resolution(config_path=cfg_path)
            self.assertEqual(res2.status, "COMPLETED")
            self.assertEqual(res1.policy_fingerprint, res2.policy_fingerprint)

            # Verify upstream raw data, manifests, and audits are bit-for-bit untouched
            for p_str, old_hash in pre_hashes.items():
                self.assertEqual(compute_file_sha256(Path(p_str)), old_hash)

            # Verify no clean_19972 materialized and no splits created
            self.assertFalse((root / "dataset" / "processed" / "clean_19972").exists())
            self.assertFalse((root / "dataset" / "processed" / "splits").exists())

    def test_04_negative_corrupt_audit_and_incompatible_overwrite_guard(self) -> None:
        images_map, labels_map = _build_synthetic_all_categories_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _create_temp_phase45_workspace(Path(tmp), images_map, labels_map)
            dal = DALCore(project_root=root)

            # Run clean first to populate decision outputs
            res_ok = dal.run_exact_duplicate_resolution(config_path=cfg_path)
            self.assertEqual(res_ok.status, "COMPLETED")

            # Incompatible existing summary triggers RuntimeError refusing silent overwrite
            sum_path = Path(res_ok.output_dir) / "duplicate_resolution_summary.json"
            sum_obj = json.loads(sum_path.read_text(encoding="utf-8"))
            sum_obj["policy_version"] = "old_incompatible_policy_v0"
            sum_path.write_text(json.dumps(sum_obj), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                dal.run_exact_duplicate_resolution(config_path=cfg_path)

            # Reset summary and corrupt Phase 4.4 verification CSV -> status FAILED
            sum_path.unlink()
            ver_csv = root / "dataset" / "processed" / "duplicate_audit" / "original_20000" / "exact" / "duplicate_verification_results.csv"
            ver_csv.write_text(
                "candidate_group_id,candidate_type,member_count,file_size_equal,byte_equal,shape_equal,dtype_equal,pixel_array_equal,passed,failure_reason\n"
                "BIN_0001,binary,2,True,False,True,True,False,False,injected verification failure\n",
                encoding="utf-8",
            )
            res_bad_ver = dal.run_exact_duplicate_resolution(config_path=cfg_path)
            self.assertEqual(res_bad_ver.status, "FAILED")
            self.assertTrue(any("failed checks" in e.lower() for e in res_bad_ver.errors))

            # Tamper fingerprint -> status FAILED
            fp_file = root / "dataset" / "processed" / "duplicate_audit" / "original_20000" / "exact" / "audit_fingerprint.sha256"
            fp_file.write_text("f" * 64 + "  exact_duplicate_summary.json\n", encoding="utf-8")
            res_bad_fp = dal.run_exact_duplicate_resolution(config_path=cfg_path)
            self.assertEqual(res_bad_fp.status, "FAILED")

    def test_05_visualization_decoupling_and_cli_execution(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        for py_file in (project_root / "Visualization").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("DAL"), f"{py_file} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("DAL"), f"{py_file} imports {node.module}")

        images_map, labels_map = _build_synthetic_all_categories_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _create_temp_phase45_workspace(Path(tmp), images_map, labels_map)
            rc_ok = RUN.main([
                "--mode", "resolve-exact-duplicates",
                "--config", str(cfg_path),
                "--project-root", str(root),
            ])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(RUN.main(["--mode", "prepare-data"]), 2)


if __name__ == "__main__":
    unittest.main()
