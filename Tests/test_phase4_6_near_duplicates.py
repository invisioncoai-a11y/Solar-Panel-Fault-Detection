"""Phase 4.6 Comprehensive Unit & Integration Tests for Near-Duplicate Detection & Similarity Grouping."""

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
from DAL.Data_Cleaning.Near_Duplicate_Detection.perceptual_hash_metrics import (
    compute_ahash_bits,
    compute_dhash_bits,
    compute_phash_bits,
    compute_single_pair_hash_metrics,
    hamming_distance,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.pixel_distance_metrics import (
    compute_pixel_distance_metrics,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.structural_similarity_metrics import (
    compute_structural_metrics,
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


def _create_temp_phase46_workspace(
    tmp_dir: Path,
    images_map: dict[str, bytes],
    labels_map: dict[str, str],
) -> tuple[Path, Path]:
    """Create isolated workspace, execute Phases 4.2, 4.4, 4.5, and wire verified Phase 4.6 config."""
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
        "project_name": "TempPhase46",
        "current_phase": "4.6",
        "approved_phases": ["1", "2", "3", "4.1", "4.2", "4.3", "4.4", "4.5", "4.6"],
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
            "block_size": 8,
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
            "generate_visualizations": True,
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
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    dal = DALCore(project_root=tmp_dir)
    load_res = dal.run_dataset_loading(config_path=cfg_path)
    if load_res.status != "COMPLETED_AND_VERIFIED":
        raise RuntimeError(f"Temp loading failed: {load_res.errors}")

    cfg_data["dataset_inspection"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    audit_res = dal.run_exact_duplicate_detection(config_path=cfg_path)
    if audit_res.status != "COMPLETED_AND_VERIFIED":
        raise RuntimeError(f"Temp exact audit failed: {audit_res.errors}")

    cfg_data["exact_duplicate_resolution"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_data["exact_duplicate_resolution"]["expected_duplicate_audit_fingerprint"] = audit_res.audit_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    res_out = dal.run_exact_duplicate_resolution(config_path=cfg_path)
    if res_out.status != "COMPLETED":
        raise RuntimeError(f"Temp resolution failed: {res_out.errors}")

    cfg_data["near_duplicate_detection"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_data["near_duplicate_detection"]["expected_duplicate_audit_fingerprint"] = audit_res.audit_fingerprint
    cfg_data["near_duplicate_detection"]["expected_cleaning_policy_fingerprint"] = res_out.policy_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    return tmp_dir, cfg_path


def _build_synthetic_near_dup_dataset() -> tuple[dict[str, bytes], dict[str, str]]:
    """Build deterministic multi-class JPEG suite testing exact-excl, chains, conflicts, bridges, hflip."""
    rng = np.random.default_rng(123)
    images_map: dict[str, bytes] = {}
    labels_map: dict[str, str] = {}

    # 1. All 12 baseline well-separated images (IDs 1000..1011)
    for idx, cname in enumerate(ALL_CLASSES):
        base = rng.integers(20 + idx * 14, 45 + idx * 14, size=(40, 24), dtype=np.uint8)
        base[0:4, 0:4] = min(255, idx * 21)
        iid = str(1000 + idx)
        images_map[iid] = _encode_gray_jpeg(base)
        labels_map[iid] = cname

    # 2. Exact duplicate pair in Phase 4.5 (IDs 10, 20 -> 10 retained, 20 excluded; NEVER counted in 4.6)
    ex_arr = rng.integers(80, 140, size=(40, 24), dtype=np.uint8)
    ex_bytes = _encode_gray_jpeg(ex_arr)
    images_map["10"] = ex_bytes
    labels_map["10"] = "Shadowing"
    images_map["20"] = ex_bytes
    labels_map["20"] = "Shadowing"

    # 3. Excluded Category B conflict pair acting as BRIDGE between Eligible 302 and Eligible 303!
    bridge_base = np.full((40, 24), 120, dtype=np.uint8)
    bridge_base[10:30, 6:18] = 180
    bridge_bytes = _encode_gray_jpeg(bridge_base)
    images_map["300"] = bridge_bytes
    labels_map["300"] = "Cracking"
    images_map["301"] = bridge_bytes
    labels_map["301"] = "Diode"

    # Perturb bridge slightly upward for 302 and downward for 303 so d(300,302)~1.0, d(300,303)~1.0, d(302,303)>=2.1!
    p302 = bridge_base.astype(np.int16) + 1
    p303 = bridge_base.astype(np.int16) - 1
    p302[::2, :] += 1  # shifts ~1.2 from base, ~2.4 from p303
    p303[::2, :] -= 1
    images_map["302"] = _encode_gray_jpeg(np.clip(p302, 0, 255).astype(np.uint8))
    labels_map["302"] = "Cracking"
    images_map["303"] = _encode_gray_jpeg(np.clip(p303, 0, 255).astype(np.uint8))
    labels_map["303"] = "Cracking"

    # 4. Transitive linear chain C1(500) -- C2(501) -- C3(502) in Hot-Spot
    c_mid = np.full((40, 24), 90, dtype=np.uint8)
    c_mid[5:15, 5:15] = 200
    c_mid[20:32, 8:18] = 40
    c_left = np.clip(c_mid.astype(np.int16) - 1, 0, 255).astype(np.uint8)
    c_right = np.clip(c_mid.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    # Give c_left and c_right extra divergence across alternating cols so RMSE(left,right) > 2.0 while <=1.5 to mid
    c_left_mod = c_left.astype(np.int16)
    c_left_mod[:, ::2] -= 1
    c_right_mod = c_right.astype(np.int16)
    c_right_mod[:, ::2] += 1
    images_map["500"] = _encode_gray_jpeg(np.clip(c_left_mod, 0, 255).astype(np.uint8))
    labels_map["500"] = "Hot-Spot"
    images_map["501"] = _encode_gray_jpeg(c_mid)
    labels_map["501"] = "Hot-Spot"
    images_map["502"] = _encode_gray_jpeg(np.clip(c_right_mod, 0, 255).astype(np.uint8))
    labels_map["502"] = "Hot-Spot"

    # 5. Cross-binary Tier 1 pair: No-Anomaly (600) vs Cell (601) differing slightly in one localized spot
    cb_norm = np.full((40, 24), 160, dtype=np.uint8)
    cb_norm[8:20, 8:16] = 175
    cb_anom = cb_norm.copy()
    cb_anom[12:14, 10:12] = 183
    images_map["600"] = _encode_gray_jpeg(cb_norm)
    labels_map["600"] = "No-Anomaly"
    images_map["601"] = _encode_gray_jpeg(cb_anom)
    labels_map["601"] = "Cell"

    # 6. Horizontal flip match (700 vs fliplr(700), asymmetric high texture -> native RMSE >> 5, hflip RMSE ~ 0)
    asym = rng.integers(30, 220, size=(40, 24), dtype=np.uint8)
    asym[:, :6] = 20
    asym[:, 18:] = 235
    # Make lossless decode roundtrip? Note JPEG compression slightly modifies values -> hflip of JPEG-decoded!
    b700 = _encode_gray_jpeg(asym)
    with Image.open(io.BytesIO(b700)) as im700:
        arr700 = np.asarray(im700)
    b701 = _encode_gray_jpeg(arr700[:, ::-1])
    images_map["700"] = b700
    labels_map["700"] = "Diode-Multi"
    images_map["701"] = b701
    labels_map["701"] = "Diode-Multi"

    return images_map, labels_map


class TestPhase46NearDuplicateDetection(unittest.TestCase):
    """Comprehensive verification suite for Phase 4.6."""

    def test_01_config_validation_forbidden_flags_and_phase_guard(self) -> None:
        assert_phase_approved("4.9")
        for locked in ["4", "5", "6", "13"]:
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked)

        imgs, lbls = _build_synthetic_near_dup_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _create_temp_phase46_workspace(Path(tmp), imgs, lbls)
            validator = ConfigurationValidator(project_root=root)
            cfg = validator.load_near_duplicate_config(cfg_path)
            self.assertEqual(cfg.primary_grouping_policy_name, "conservative_multisignal_v1")
            self.assertEqual(cfg.ssim_window_size, 7)

            base_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            for forbidden in (
                "allow_file_deletion",
                "allow_file_movement",
                "allow_sample_exclusion",
                "allow_label_modification",
                "allow_automatic_relabeling",
                "materialize_cleaned_dataset",
                "enable_dataset_splitting",
                "enable_model_conflict_resolution",
                "enable_training_or_inference",
            ):
                bad = json.loads(json.dumps(base_yaml))
                bad["near_duplicate_detection"][forbidden] = True
                bad_p = root / f"bad_{forbidden}.yaml"
                bad_p.write_text(yaml.safe_dump(bad), encoding="utf-8")
                with self.assertRaises(ConfigurationError):
                    validator.load_near_duplicate_config(bad_p)

    def test_02_pixel_structural_and_perceptual_hash_mathematical_correctness(self) -> None:
        # uint8 overflow & wraparound safety check (10 vs 250 -> |diff|=240, NOT 16)
        a_u8 = np.full((40, 24), 10, dtype=np.uint8)
        b_u8 = np.full((40, 24), 250, dtype=np.uint8)
        pm = compute_pixel_distance_metrics(a_u8, b_u8)
        self.assertAlmostEqual(pm.rmse, 240.0, places=5)
        self.assertAlmostEqual(pm.mae, 240.0, places=5)
        self.assertEqual(pm.max_abs_diff, 240)
        self.assertEqual(pm.pixel_equality_ratio, 0.0)
        self.assertEqual(pm.diff_le_5_ratio, 0.0)

        # Analytical partial difference check: 24 pixels shifted by +3, rest identical (960 total -> 3*sqrt(24/960) = 0.474342)
        c_u8 = np.full((40, 24), 100, dtype=np.uint8)
        d_u8 = c_u8.copy()
        d_u8[0, :] = 103
        pm2 = compute_pixel_distance_metrics(c_u8, d_u8)
        self.assertAlmostEqual(pm2.rmse, float(np.sqrt(24 * 9 / 960)), places=5)
        self.assertAlmostEqual(pm2.mae, 24 * 3 / 960, places=5)
        self.assertEqual(pm2.max_abs_diff, 3)
        self.assertAlmostEqual(pm2.pixel_equality_ratio, 936 / 960, places=5)
        self.assertAlmostEqual(pm2.diff_le_2_ratio, 936 / 960, places=5)
        self.assertAlmostEqual(pm2.diff_le_5_ratio, 1.0, places=5)

        # Structural SSIM/NCC constant-image safety (no NaN / ZeroDivisionError)
        sm_same = compute_structural_metrics(a_u8, a_u8, win_size=7, data_range=255)
        self.assertAlmostEqual(sm_same.ssim, 1.0, places=6)
        self.assertAlmostEqual(sm_same.ncc, 1.0, places=6)

        sm_const_diff = compute_structural_metrics(a_u8, np.full((40, 24), 12, dtype=np.uint8))
        expected_const_ssim = (2.0 * 10.0 * 12.0 + 6.5025) / (100.0 + 144.0 + 6.5025)
        self.assertAlmostEqual(sm_const_diff.ssim, expected_const_ssim, places=5)
        self.assertEqual(sm_const_diff.ncc, 0.0)

        # Perceptual hash determinism + constant-image behavior
        grad = np.tile(np.linspace(20, 220, 24, dtype=np.uint8), (40, 1))
        self.assertEqual(hamming_distance(compute_ahash_bits(grad), compute_ahash_bits(grad)), 0)
        self.assertEqual(hamming_distance(compute_dhash_bits(grad), compute_dhash_bits(grad)), 0)
        self.assertEqual(hamming_distance(compute_phash_bits(grad), compute_phash_bits(grad)), 0)
        hm_flipped = compute_single_pair_hash_metrics(grad, grad[:, ::-1])
        self.assertGreater(hm_flipped.dhash_hamming, 20)

    def test_03_exhaustive_discovery_chaining_bridges_hflip_and_determinism(self) -> None:
        imgs, lbls = _build_synthetic_near_dup_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _create_temp_phase46_workspace(Path(tmp), imgs, lbls)
            arch_p = root / "dataset" / "InfraredSolarModules" / "2020-02-14_InfraredSolarModules.zip"
            res_p = root / "dataset" / "processed" / "cleaning_decisions" / "original_20000" / "exact" / "policy_fingerprint.sha256"
            pre_arch_sha = compute_file_sha256(arch_p)
            pre_res_sha = compute_file_sha256(res_p)

            dal = DALCore(project_root=root)
            r1 = dal.run_near_duplicate_detection(config_path=cfg_path)
            self.assertEqual(r1.status, "COMPLETED")
            self.assertEqual(r1.errors, [])
            self.assertEqual(r1.original_samples, len(imgs))
            self.assertEqual(r1.eligible_samples, len(imgs) - 3)  # IDs 20, 300, 301 excluded in Phase 4.5
            self.assertTrue(r1.search_exhaustive)
            self.assertEqual(r1.possible_pairs_original, len(imgs) * (len(imgs) - 1) // 2)
            self.assertEqual(r1.possible_pairs_eligible, (len(imgs) - 3) * (len(imgs) - 4) // 2)
            self.assertTrue(r1.consistency_validation.passed)
            self.assertEqual(len(r1.generated_artifacts), 28)
            self.assertEqual(len(r1.generated_visualizations), 18)

            out_dir = Path(r1.output_dir)
            for p_str in r1.generated_artifacts + r1.generated_visualizations:
                self.assertTrue(Path(p_str).is_file(), f"Missing artifact: {p_str}")

            # Verify no exact duplicate pair (10, 20) or (300, 301) leaked into non-exact candidate table
            with (out_dir / "original_population_candidate_pairs.csv").open("r", encoding="utf-8", newline="") as f:
                orig_pairs = list(csv.DictReader(f))
            pair_ids_orig = {r["canonical_pair_id"] for r in orig_pairs}
            self.assertNotIn("ISM_00010__ISM_00020", pair_ids_orig)
            self.assertNotIn("ISM_00300__ISM_00301", pair_ids_orig)
            self.assertEqual(len(pair_ids_orig), len(orig_pairs))  # zero repeated unordered pairs
            self.assertTrue(all(r["sample_id_a"] != r["sample_id_b"] for r in orig_pairs))  # zero self-pairs

            # Cross-binary (600, 601) discovered & retained without exclusion
            with (out_dir / "cross_binary_similarity_pairs.csv").open("r", encoding="utf-8", newline="") as f:
                cb_pairs = list(csv.DictReader(f))
            self.assertTrue(any({r["image_id_a"], r["image_id_b"]} == {"600", "601"} for r in cb_pairs))

            # Hflip isolated match discovered for (700, 701) and NOT grouped in native assignments
            with (out_dir / "transformation_similarity_candidates.csv").open("r", encoding="utf-8", newline="") as f:
                tr_rows = list(csv.DictReader(f))
            self.assertTrue(
                any(r["transform_name"] == "hflip" and {r["image_id_a"], r["image_id_b"]} == {"700", "701"} for r in tr_rows)
            )
            with (out_dir / "candidate_group_assignments.csv").open("r", encoding="utf-8", newline="") as f:
                asgn_rows = list(csv.DictReader(f))
            self.assertEqual(len(asgn_rows), r1.eligible_samples)
            grp_by_img = {r["original_image_id"]: r["similarity_group_id"] for r in asgn_rows}
            self.assertNotIn("20", grp_by_img)
            self.assertNotIn("300", grp_by_img)
            self.assertNotIn("301", grp_by_img)
            self.assertNotEqual(grp_by_img["700"], grp_by_img["701"])  # transform match never merged natively

            # Bridge analysis detects 300/301 connecting 302 and 303 in Original Population graph
            with (out_dir / "excluded_sample_bridge_analysis.csv").open("r", encoding="utf-8", newline="") as f:
                br_rows = list(csv.DictReader(f))
            self.assertTrue(any(r["re_admitted_to_eligible"] == "False" for r in br_rows))

            # Repeat run: identical deterministic fingerprints
            r2 = dal.run_near_duplicate_detection(config_path=cfg_path)
            self.assertEqual(r1.near_duplicate_audit_fingerprint, r2.near_duplicate_audit_fingerprint)
            self.assertEqual(r1.candidate_grouping_fingerprint, r2.candidate_grouping_fingerprint)

            # Raw & prior phase immutability
            self.assertEqual(compute_file_sha256(arch_p), pre_arch_sha)
            self.assertEqual(compute_file_sha256(res_p), pre_res_sha)
            self.assertFalse((root / "dataset" / "processed" / "clean_19972").exists())
            self.assertFalse((root / "dataset" / "processed" / "splits").exists())

    def test_04_negative_bad_fingerprints_missing_inputs_and_overwrite_guard(self) -> None:
        imgs, lbls = _build_synthetic_near_dup_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _create_temp_phase46_workspace(Path(tmp), imgs, lbls)
            dal = DALCore(project_root=root)

            res_ok = dal.run_near_duplicate_detection(config_path=cfg_path)
            self.assertEqual(res_ok.status, "COMPLETED")

            # Incompatible existing summary triggers RuntimeError refusing silent overwrite
            sum_p = Path(res_ok.output_dir) / "near_duplicate_summary.json"
            sum_obj = json.loads(sum_p.read_text(encoding="utf-8"))
            sum_obj["grouping_policy_version"] = "stale_v0"
            sum_p.write_text(json.dumps(sum_obj), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                dal.run_near_duplicate_detection(config_path=cfg_path)

            # Remove summary, tamper Phase 4.5 policy fingerprint -> status FAILED
            sum_p.unlink()
            fp_p = root / "dataset" / "processed" / "cleaning_decisions" / "original_20000" / "exact" / "policy_fingerprint.sha256"
            fp_p.write_text("0" * 64 + "  duplicate_resolution_summary.json\n", encoding="utf-8")
            res_bad = dal.run_near_duplicate_detection(config_path=cfg_path)
            self.assertEqual(res_bad.status, "FAILED")
            self.assertTrue(any("fingerprint" in e.lower() for e in res_bad.errors))

            # Delete eligible manifest -> status FAILED
            elig_p = root / "dataset" / "processed" / "cleaning_decisions" / "original_20000" / "exact" / "eligible_samples_manifest.csv"
            elig_p.unlink()
            res_missing = dal.run_near_duplicate_detection(config_path=cfg_path)
            self.assertEqual(res_missing.status, "FAILED")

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

        imgs, lbls = _build_synthetic_near_dup_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg_path = _create_temp_phase46_workspace(Path(tmp), imgs, lbls)
            rc_ok = RUN.main([
                "--mode", "detect-near-duplicates",
                "--config", str(cfg_path),
                "--project-root", str(root),
            ])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(RUN.main(["--mode", "prepare-data"]), 2)


if __name__ == "__main__":
    unittest.main()
