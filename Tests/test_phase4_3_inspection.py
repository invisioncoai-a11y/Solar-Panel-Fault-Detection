"""Phase 4.3 Unit & Integration Tests for Manifest Validation, Image Quality,
Pixel/Spatial Statistics, Class Imbalance, Ordering, Visualization, DALCore, and CLI."""

import ast
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image
import yaml

from DAL.Dataset_Inspection_and_Validation.class_distribution_analyzer import (
    analyze_class_distribution,
)
from DAL.Dataset_Inspection_and_Validation.class_imbalance_analyzer import (
    analyze_class_imbalance,
)
from DAL.Dataset_Inspection_and_Validation.image_quality_inspector import (
    assess_image_quality,
)
from DAL.Dataset_Inspection_and_Validation.pixel_statistics_inspector import (
    compute_image_pixel_statistics,
)
from DAL.Dataset_Inspection_and_Validation.spatial_intensity_analyzer import (
    SpatialIntensityAccumulator,
)
from DAL.Dataset_Loading.image_loader import load_native_image
from DAL.dal_core import DALCore
import RUN
from Utilities.hashing import compute_file_sha256
from Utilities.phase_guard import PhaseLockError, assert_phase_approved

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _encode_gray(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _create_phase43_temp_workspace(tmp_dir: Path) -> tuple[Path, Path]:
    """Create a complete synthetic temp workspace with loaded original_20000 manifest."""
    cfg_dir = tmp_dir / "Configuration"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ds_root = tmp_dir / "dataset" / "InfraredSolarModules"
    ext_root = ds_root / "extracted" / "InfraredSolarModules"
    img_dir = ext_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    arr0 = np.full((40, 24), 40, dtype=np.uint8)
    arr1 = (np.arange(960) % 256).astype(np.uint8).reshape(40, 24)
    arr2 = np.full((40, 24), 160, dtype=np.uint8)
    arr2[10:20, 6:14] = 240
    imgs = {
        "0.jpg": _encode_gray(arr0),
        "1.jpg": _encode_gray(arr1),
        "2.jpg": _encode_gray(arr2),
        "3.jpg": _encode_gray(np.full((40, 24), 130, dtype=np.uint8)),
    }
    for name, b in imgs.items():
        (img_dir / name).write_bytes(b)

    meta_bytes = json.dumps({
        "0": {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"},
        "1": {"image_filepath": "images/1.jpg", "anomaly_class": "Diode"},
        "2": {"image_filepath": "images/2.jpg", "anomaly_class": "No-Anomaly"},
        "3": {"image_filepath": "images/3.jpg", "anomaly_class": "No-Anomaly"},
    }).encode("utf-8")
    (ext_root / "module_metadata.json").write_bytes(meta_bytes)

    arch = ds_root / "2020-02-14_InfraredSolarModules.zip"
    with zipfile.ZipFile(arch, "w") as zf:
        zf.writestr("InfraredSolarModules/module_metadata.json", meta_bytes)
        for name, b in imgs.items():
            zf.writestr(f"InfraredSolarModules/images/{name}", b)

    (ds_root / "README.md").write_text("temp", encoding="utf-8")
    (ds_root / "LICENSE").write_text("temp", encoding="utf-8")
    arch_sha = compute_file_sha256(arch)
    ann_sha = compute_file_sha256(ext_root / "module_metadata.json")

    cfg_path = cfg_dir / "base_config.yaml"
    cfg_data = {
        "project_name": "TempPhase43",
        "current_phase": "4.3",
        "approved_phases": ["1", "2", "3", "4.1", "4.2", "4.3"],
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
            "expected_image_count": 4,
            "expected_annotation_count": 4,
            "expected_normal_count": 2,
            "expected_anomaly_count": 2,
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
            "expected_class_counts": {"Cell": 1, "Diode": 1, "No-Anomaly": 2},
            "known_limitations": ["Temp limitation"],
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
            "generate_eda_visualizations": True,
            "compute_spatial_statistics": True,
            "compute_ordering_analysis": True,
            "image_quality_thresholds": {
                "constant_std_eps": 1e-6,
                "black_max_pixel": 0,
                "white_min_pixel": 255,
                "low_contrast_rms_threshold": 5.0,
                "low_contrast_michelson_threshold": 0.10,
                "high_contrast_rms_threshold": 50.0,
                "underexposure_mean_threshold": 50.0,
                "overexposure_mean_threshold": 220.0,
                "clipping_low_prop_threshold": 0.05,
                "clipping_high_prop_threshold": 0.05,
                "low_dynamic_range_threshold": 20,
                "jpeg_blockiness_ratio_threshold": 2.0,
            },
            "pixel_statistics": {"percentiles": [1, 5, 25, 50, 75, 95, 99], "histogram_bins": 256, "progress_log_interval": 2},
            "visualization_settings": {"variability_samples_per_class": 2, "interclass_samples_per_class": 1, "figure_dpi": 72},
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    load_res = DALCore(project_root=tmp_dir).run_dataset_loading(config_path=cfg_path)
    cfg_data["dataset_inspection"]["expected_manifest_fingerprint"] = load_res.manifest_fingerprint
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    return tmp_dir, cfg_path


class TestPhase43DatasetInspection(unittest.TestCase):
    def test_01_pixel_statistics_and_numerical_stability(self) -> None:
        # Half 0, half 255 -> mean=127.5, std=127.5, entropy=1.0 bit, michelson=1.0
        half = np.zeros((40, 24), dtype=np.uint8)
        half[:20, :] = 255
        st = compute_image_pixel_statistics(half, "S0", "0", "Cell", 1, [25, 50, 75])
        self.assertAlmostEqual(st.mean_intensity, 127.5, places=4)
        self.assertAlmostEqual(st.std_intensity, 127.5, places=4)
        self.assertAlmostEqual(st.entropy_bits, 1.0, places=5)
        self.assertAlmostEqual(st.michelson_contrast, 1.0, places=5)
        self.assertAlmostEqual(st.zero_proportion, 0.5, places=5)
        self.assertAlmostEqual(st.max255_proportion, 0.5, places=5)

        # Constant all-black and all-white stability (zero variance, finite skew/kurt/entropy)
        black = np.zeros((40, 24), dtype=np.uint8)
        st_b = compute_image_pixel_statistics(black, "S1", "1", "No-Anomaly", 0, [50])
        self.assertEqual(st_b.entropy_bits, 0.0)
        self.assertEqual(st_b.skewness, 0.0)
        self.assertEqual(st_b.kurtosis, 0.0)
        self.assertEqual(st_b.michelson_contrast, 0.0)
        self.assertTrue(math.isfinite(st_b.rms_contrast))

        empty_st = compute_image_pixel_statistics(np.array([], dtype=np.uint8), "S2", "2", "Cell", 1, [50])
        self.assertEqual(empty_st.entropy_bits, 0.0)

    def test_02_image_quality_indicators_on_synthetic_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            thresholds = {
                "constant_std_eps": 1e-6,
                "black_max_pixel": 0.0,
                "white_min_pixel": 255.0,
                "low_contrast_rms_threshold": 5.0,
                "low_contrast_michelson_threshold": 0.10,
                "high_contrast_rms_threshold": 50.0,
                "underexposure_mean_threshold": 50.0,
                "overexposure_mean_threshold": 220.0,
                "clipping_low_prop_threshold": 0.05,
                "clipping_high_prop_threshold": 0.05,
                "low_dynamic_range_threshold": 20.0,
                "jpeg_blockiness_ratio_threshold": 2.0,
            }
            black_p = p / "black.png"
            white_p = p / "white.png"
            Image.fromarray(np.zeros((40, 24), dtype=np.uint8), mode="L").save(black_p)
            Image.fromarray(np.full((40, 24), 255, dtype=np.uint8), mode="L").save(white_p)

            lb = load_native_image(black_p)
            lw = load_native_image(white_p)
            sb = compute_image_pixel_statistics(lb.array, "SB", "0", "Offline-Module", 1, [50])
            sw = compute_image_pixel_statistics(lw.array, "SW", "1", "Hot-Spot", 1, [50])

            qb = assess_image_quality("SB", "0", "Offline-Module", 100, lb, sb, thresholds)
            qw = assess_image_quality("SW", "1", "Hot-Spot", 100, lw, sw, thresholds)
            self.assertTrue(qb.is_constant and qb.is_completely_black and qb.low_contrast and qb.high_clipping_candidate)
            self.assertTrue(qw.is_constant and qw.is_completely_white and qw.overexposed_candidate)

    def test_03_class_imbalance_and_spatial_stats(self) -> None:
        from Contracts.dataset_contracts import ClassDistributionRecord
        recs = [
            ClassDistributionRecord(0, "Cell", "Anomaly (1)", 100, 100, 0, 50.0, 100.0),
            ClassDistributionRecord(7, "Diode-Multi", "Anomaly (1)", 10, 10, 0, 5.0, 9.0909),
            ClassDistributionRecord(11, "No-Anomaly", "Normal (0)", 90, 90, 0, 45.0, None),
        ]
        imb = analyze_class_imbalance(recs)
        self.assertEqual(imb["multiclass_imbalance_ratio"], 10.0)
        self.assertEqual(imb["anomaly_only_imbalance_ratio"], 10.0)

        sp = SpatialIntensityAccumulator(40, 24)
        a = np.full((40, 24), 100, dtype=np.uint8)
        a[10:30, 6:18] = 200
        sp.update(a, "Cell")
        fin = sp.finalize()
        self.assertAlmostEqual(fin["per_class_spatial_summary"]["Cell"]["center_mean"], 200.0, places=2)
        self.assertAlmostEqual(fin["per_class_spatial_summary"]["Cell"]["border_mean"], 100.0, places=2)

    def test_04_manifest_corruption_detection_and_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws_root, cfg_path = _create_phase43_temp_workspace(Path(tmp))
            dal = DALCore(project_root=ws_root)
            res = dal.run_dataset_inspection(config_path=cfg_path)
            self.assertEqual(res.status, "COMPLETED_AND_VERIFIED")
            self.assertEqual(res.inspected_samples, 4)
            self.assertEqual(res.confirmed_structural_errors, 0)
            self.assertEqual(len(res.generated_visualizations), 18)
            for vp in res.generated_visualizations:
                self.assertTrue(Path(vp).is_file())

            # CLI success & locked Phase 4.4 check
            rc_ok = RUN.main(["--mode", "inspect-dataset", "--config", str(cfg_path), "--project-root", str(ws_root)])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(RUN.main(["--mode", "prepare-data"]), 2)

            # Negative test: corrupt fingerprint causes strict integrity fail safely
            fp_file = ws_root / "dataset/processed/manifests/original_20000/manifest_fingerprint.sha256"
            fp_file.write_text("deadbeef  dataset_manifest.csv\n", encoding="utf-8")
            bad_res = dal.run_dataset_inspection(config_path=cfg_path)
            self.assertEqual(bad_res.status, "FAILED")
            self.assertTrue(any("fingerprint mismatch" in e.lower() for e in bad_res.errors))

    def test_05_phase_guard_and_zero_circular_dependency_between_visualization_and_dal(self) -> None:
        assert_phase_approved("4.3")
        assert_phase_approved("4.4")
        assert_phase_approved("4.5")
        assert_phase_approved("4.9")
        for locked in ["4", "5", "6", "13"]:
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked)

        # Parse Visualization AST to verify ZERO imports from DAL
        for py_file in (PROJECT_ROOT / "Visualization").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith("DAL"), f"Circular import in {py_file}: {node.module}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("DAL"), f"Circular import in {py_file}: {alias.name}")


if __name__ == "__main__":
    unittest.main()
