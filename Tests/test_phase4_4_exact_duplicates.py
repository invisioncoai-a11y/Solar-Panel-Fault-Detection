"""Phase 4.4 Unit & Integration Tests for Exact Duplicate Detection, Verification,
Unified Grouping, Label Consistency, Conflict Matrix, Policy Preview, DALCore, and CLI."""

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
from Contracts.dataset_contracts import DatasetSampleRecord
from DAL.Data_Cleaning.Exact_Duplicate_Detection.binary_duplicate_detector import (
    detect_binary_duplicate_candidates,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.duplicate_group_builder import (
    build_unified_duplicate_groups,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.duplicate_label_analyzer import (
    analyze_labels_and_distributions,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.duplicate_policy_preview import (
    build_policy_preview,
)
from DAL.Data_Cleaning.Exact_Duplicate_Detection.pixel_duplicate_detector import (
    detect_pixel_duplicate_candidates,
)
from DAL.dal_core import DALCore
import RUN
from Utilities.hashing import compute_bytes_sha256, compute_file_sha256
from Utilities.phase_guard import PhaseLockError, assert_phase_approved


def _encode_gray_jpeg(arr: np.ndarray, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _encode_gray_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _create_temp_phase44_workspace(
    tmp_dir: Path,
    images_map: dict[str, bytes],
    labels_map: dict[str, str],
) -> tuple[Path, Path]:
    """Create isolated workspace with original_20000 manifest and exact duplicate config."""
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
        "project_name": "TempPhase44",
        "current_phase": "4.4",
        "approved_phases": ["1", "2", "3", "4.1", "4.2", "4.3", "4.4"],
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
            "expected_normal_count": max(1, normal_cnt) if normal_cnt else 0,
            "expected_anomaly_count": anom_cnt,
            "expected_num_classes": 12,
            "class_taxonomy": [
                "Cell", "Cell-Multi", "Cracking", "Hot-Spot",
                "Hot-Spot-Multi", "Shadowing", "Diode", "Diode-Multi",
                "Vegetation", "Soiling", "Offline-Module", "No-Anomaly",
            ],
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
            "generate_visualizations": True,
            "strict_integrity_verification": True,
            "audit_only": True,
            "allow_sample_deletion": False,
            "allow_sample_exclusion": False,
            "allow_annotation_modification": False,
            "materialize_cleaned_dataset": False,
            "visualization_settings": {"random_seed": 42, "same_class_examples_limit": 4, "figure_dpi": 72},
        },
    }
    # Ensure expected_normal_count + expected_anomaly_count == expected_image_count
    cfg_data["dataset_acquisition"]["expected_normal_count"] = normal_cnt
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    load_res = DALCore(project_root=tmp_dir).run_dataset_loading(config_path=cfg_path)
    cfg_data["dataset_inspection"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    return tmp_dir, cfg_path


class TestPhase44ExactDuplicates(unittest.TestCase):
    def test_01_zero_duplicates_distinct_images_and_shape_guard(self) -> None:
        # Distinct images AND same flat intensities across different dimensions (40x24 vs 32x30)
        flat = np.arange(960, dtype=np.uint8) % 200
        flat_sha = compute_bytes_sha256(flat.tobytes())
        s_a = DatasetSampleRecord("ISM_0", "0", "images/0.jpg", "Cell", 0, 1, 24, 40, 1, "L", "JPEG", "uint8", 8, 0, 199, 500, "f1" * 32, flat_sha, True, True)
        s_b = DatasetSampleRecord("ISM_1", "1", "images/1.jpg", "Cell", 0, 1, 30, 32, 1, "L", "JPEG", "uint8", 8, 0, 199, 500, "f2" * 32, flat_sha, True, True)
        s_c = DatasetSampleRecord("ISM_2", "2", "images/2.jpg", "No-Anomaly", 11, 0, 24, 40, 1, "L", "JPEG", "uint8", 8, 10, 210, 510, "f3" * 32, "p3" * 32, True, True)

        bg, _, uf = detect_binary_duplicate_candidates([s_a, s_b, s_c])
        pg, _, up = detect_pixel_duplicate_candidates([s_a, s_b, s_c])
        self.assertEqual(uf, 3)
        self.assertEqual(up, 2)
        self.assertEqual(bg, [])
        self.assertEqual(pg, [])  # Different dimensions (24x40 vs 30x32) MUST NOT match!

        # End-to-end 0-duplicate workspace with empty conflict CSVs
        with tempfile.TemporaryDirectory() as tmp:
            a0 = np.full((40, 24), 50, dtype=np.uint8)
            a1 = np.full((40, 24), 180, dtype=np.uint8)
            root, cfg = _create_temp_phase44_workspace(
                Path(tmp),
                {"0": _encode_gray_jpeg(a0), "1": _encode_gray_jpeg(a1)},
                {"0": "Cell", "1": "No-Anomaly"},
            )
            res = DALCore(project_root=root).run_exact_duplicate_detection(config_path=cfg)
            self.assertEqual(res.status, "COMPLETED_AND_VERIFIED")
            self.assertEqual(res.unified_duplicate_groups, 0)
            self.assertEqual(res.exact_duplicate_pairs, 0)
            self.assertEqual(res.hypothetical_cleaned_count_shared, 2)
            self.assertTrue((Path(res.output_dir) / "binary_label_conflicts.csv").is_file())

    def test_02_multi_member_group_categories_a_b_c_and_policy_preview(self) -> None:
        # Build synthetic dataset with:
        # - Size-3 Category A group (IDs 10, 20, 30 -> all Diode): 3 members, 3 pairs, 2 excess
        # - Size-2 Category B group (IDs 40=Offline-Module, 50=Cracking): cross-class, same-binary
        # - Size-2 Category C group (IDs 60=Cell, 70=No-Anomaly): cross-class, cross-binary
        # - ID 80 unique No-Anomaly
        with tempfile.TemporaryDirectory() as tmp:
            arr_a = np.full((40, 24), 90, dtype=np.uint8)
            arr_a[5:10, 5:10] = 200
            bytes_a = _encode_gray_jpeg(arr_a)

            arr_b = np.full((40, 24), 140, dtype=np.uint8)
            arr_b[15:25, 8:16] = 230
            bytes_b = _encode_gray_jpeg(arr_b)

            arr_c = np.full((40, 24), 205, dtype=np.uint8)
            bytes_c = _encode_gray_jpeg(arr_c)

            arr_u = np.full((40, 24), 115, dtype=np.uint8)
            bytes_u = _encode_gray_jpeg(arr_u)

            imgs = {
                "10": bytes_a, "20": bytes_a, "30": bytes_a,
                "40": bytes_b, "50": bytes_b,
                "60": bytes_c, "70": bytes_c,
                "80": bytes_u,
            }
            labels = {
                "10": "Diode", "20": "Diode", "30": "Diode",
                "40": "Offline-Module", "50": "Cracking",
                "60": "Cell", "70": "No-Anomaly",
                "80": "No-Anomaly",
            }
            root, cfg = _create_temp_phase44_workspace(Path(tmp), imgs, labels)
            dal = DALCore(project_root=root)
            res = dal.run_exact_duplicate_detection(config_path=cfg)
            res_repeat = dal.run_exact_duplicate_detection(config_path=cfg)

            self.assertEqual(res.status, "COMPLETED_AND_VERIFIED")
            self.assertEqual(res.audit_fingerprint, res_repeat.audit_fingerprint)
            self.assertEqual(res.total_samples, 8)
            self.assertEqual(res.binary_duplicate_groups, 3)
            self.assertEqual(res.pixel_duplicate_groups, 3)
            self.assertEqual(res.unified_duplicate_groups, 3)
            self.assertEqual(res.images_involved, 7)
            self.assertEqual(res.exact_duplicate_pairs, 5)  # 3 + 1 + 1
            self.assertEqual(res.excess_copies, 4)          # 2 + 1 + 1
            self.assertEqual(res.same_class_groups, 1)
            self.assertEqual(res.cross_class_groups, 2)
            self.assertEqual(res.cross_binary_groups, 1)
            self.assertEqual(res.verification_failures, 0)
            # Shared policy drops: 2 (Cat A excess) + 2 (Cat B both) + 2 (Cat C both) = 6 -> 8 - 6 = 2
            self.assertEqual(res.hypothetical_cleaned_count_shared, 2)
            # Binary alt drops: 2 (Cat A excess) + 1 (Cat B excess) + 2 (Cat C both) = 5 -> 8 - 5 = 3
            self.assertEqual(res.hypothetical_cleaned_count_binary_alt, 3)
            self.assertEqual(len(res.generated_visualizations), 8)

            # Verify original manifest untouched
            with (root / "dataset/processed/manifests/original_20000/dataset_manifest.csv").open("r") as f:
                self.assertEqual(sum(1 for _ in csv.DictReader(f)), 8)

    def test_03_pixel_identical_but_binary_different_detection(self) -> None:
        # Exact uncompressed constant-0 pixel array encoded with two distinct byte payloads (JPEG headers)
        arr = np.full((40, 24), 128, dtype=np.uint8)
        b1 = _encode_gray_jpeg(arr, quality=100)
        # Re-save with an EXIF/APP comment segment inside JPEG so decoded pixels stay identical while bytes differ!
        buf2 = io.BytesIO()
        from PIL import PngImagePlugin
        img = Image.fromarray(arr, mode="L")
        img.info["comment"] = b"EXTRA_HEADER_BYTES"
        # Use progressive/optimize flag difference with quality=100 on constant image -> 128 stays 128!
        img.save(buf2, format="JPEG", quality=100, optimize=True)
        b2 = buf2.getvalue()
        if compute_bytes_sha256(b1) == compute_bytes_sha256(b2):
            # Force harmless trailing JPEG EOI comment pad if encoder produced identical bytes
            b2 = b1 + b"\x00"
        arr1 = np.asarray(Image.open(io.BytesIO(b1)))
        arr2 = np.asarray(Image.open(io.BytesIO(b2)))
        self.assertTrue(np.array_equal(arr1, arr2))

        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = _create_temp_phase44_workspace(
                Path(tmp),
                {"0": b1, "1": b2, "2": _encode_gray_jpeg(np.full((40, 24), 20, dtype=np.uint8))},
                {"0": "Soiling", "1": "Soiling", "2": "No-Anomaly"},
            )
            res = DALCore(project_root=root).run_exact_duplicate_detection(config_path=cfg)
            self.assertEqual(res.status, "COMPLETED_AND_VERIFIED")
            self.assertEqual(res.binary_duplicate_groups, 0)
            self.assertEqual(res.pixel_duplicate_groups, 1)
            self.assertEqual(res.unified_duplicate_groups, 1)
            out_dir = Path(res.output_dir)
            with (out_dir / "unified_duplicate_groups.csv").open("r", encoding="utf-8") as fh:
                unified_rows = list(csv.DictReader(fh))
            self.assertEqual(unified_rows[0]["relationship_type"], "pixel_identical_binary_different")

    def test_04_simulated_hash_collision_and_manifest_corruption_stop_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a0 = np.full((40, 24), 55, dtype=np.uint8)
            a1 = np.full((40, 24), 200, dtype=np.uint8)
            root, cfg = _create_temp_phase44_workspace(
                Path(tmp),
                {"0": _encode_gray_jpeg(a0), "1": _encode_gray_jpeg(a1), "2": _encode_gray_jpeg(a1)},
                {"0": "Cell", "1": "Cell", "2": "No-Anomaly"},
            )
            # Disable strict fingerprint check so we can simulate an actual SHA collision in CSV hashes!
            raw_cfg = yaml.safe_load(cfg.read_text(encoding="utf-8"))
            raw_cfg["exact_duplicate_detection"]["strict_integrity_verification"] = False
            cfg.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")

            # Mutate manifest row 1 hashes in temp fixture to equal row 0 (simulating SHA collision!)
            man_csv = root / "dataset/processed/manifests/original_20000/dataset_manifest.csv"
            with man_csv.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            headers = list(rows[0].keys())
            rows[1]["file_sha256"] = rows[0]["file_sha256"]
            rows[1]["pixel_sha256"] = rows[0]["pixel_sha256"]
            with man_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=headers)
                w.writeheader()
                w.writerows(rows)

            res = DALCore(project_root=root).run_exact_duplicate_detection(config_path=cfg)
            self.assertEqual(res.status, "FAILED")
            self.assertGreater(res.verification_failures, 0)
            self.assertTrue(any("CRITICAL" in e for e in res.errors))

    def test_05_config_audit_only_guard_phase_lock_and_cli(self) -> None:
        assert_phase_approved("4.4")
        assert_phase_approved("4.5")
        assert_phase_approved("4.9")
        for locked in ["4", "5", "6", "13"]:
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked)

        with tempfile.TemporaryDirectory() as tmp:
            a0 = np.full((40, 24), 70, dtype=np.uint8)
            a_norm = np.full((40, 24), 190, dtype=np.uint8)
            root, cfg = _create_temp_phase44_workspace(
                Path(tmp),
                {"0": _encode_gray_jpeg(a0), "1": _encode_gray_jpeg(a0), "2": _encode_gray_jpeg(a_norm)},
                {"0": "Diode", "1": "Diode", "2": "No-Anomaly"},
            )
            # Reject forbidden deletion/exclusion settings
            raw_cfg = yaml.safe_load(cfg.read_text(encoding="utf-8"))
            for bad_flag in ("allow_sample_deletion", "allow_sample_exclusion", "materialize_cleaned_dataset"):
                mut = json.loads(json.dumps(raw_cfg))
                mut["exact_duplicate_detection"][bad_flag] = True
                bad_p = root / f"Configuration/bad_{bad_flag}.yaml"
                bad_p.write_text(yaml.safe_dump(mut), encoding="utf-8")
                with self.assertRaises(ConfigurationError):
                    ConfigurationValidator(project_root=root).load_exact_duplicate_config(bad_p)

            rc_ok = RUN.main([
                "--mode", "detect-exact-duplicates",
                "--config", str(cfg),
                "--project-root", str(root),
            ])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(RUN.main(["--mode", "prepare-data"]), 2)


if __name__ == "__main__":
    unittest.main()
