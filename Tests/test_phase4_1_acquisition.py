"""Phase 4.1 Unit & Integration Tests for Configuration, Dataset Acquisition, DALCore, and CLI."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from Configuration.schema_validator import (
    ConfigurationError,
    ConfigurationValidator,
    resolve_relative_to_root,
)
from DAL.Data_Acquisition.archive_discovery import discover_archive
from DAL.Data_Acquisition.checksum_verifier import verify_archive_checksum
from DAL.Data_Acquisition.local_dataset_discovery import discover_local_dataset
from DAL.dal_core import DALCore
import RUN
from Utilities.phase_guard import PhaseLockError, assert_phase_approved

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_REAL_SHA256 = "b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e"


def _build_temp_dataset_workspace(tmp_dir: Path) -> tuple[Path, Path, str]:
    """Create a self-contained synthetic temporary project workspace for safe negative/positive tests."""
    cfg_dir = tmp_dir / "Configuration"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ds_root = tmp_dir / "dataset" / "InfraredSolarModules"
    ext_root = ds_root / "extracted" / "InfraredSolarModules"
    img_dir = ext_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    archive_file = ds_root / "2020-02-14_InfraredSolarModules.zip"
    payload = b"PK\x03\x04SYNTHETIC_ARCHIVE_BYTES"
    archive_file.write_bytes(payload)
    archive_sha = hashlib.sha256(payload).hexdigest()

    (ds_root / "README.md").write_text("temp readme", encoding="utf-8")
    (ds_root / "LICENSE").write_text("temp license", encoding="utf-8")
    (img_dir / "0.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    ann_file = ext_root / "module_metadata.json"
    ann_file.write_text(json.dumps({"0": {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"}}), encoding="utf-8")

    cfg_path = cfg_dir / "base_config.yaml"
    cfg_data = {
        "project_name": "TempTest",
        "current_phase": "4.1",
        "approved_phases": ["1", "2", "3", "4.1"],
        "dataset_acquisition": {
            "dataset_name": "InfraredSolarModules",
            "dataset_source": "Temp Fixture",
            "repository_url": "https://github.com/RaptorMaps/InfraredSolarModules",
            "dataset_root_path": "dataset/InfraredSolarModules",
            "archive_path": "dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip",
            "extracted_dataset_path": "dataset/InfraredSolarModules/extracted/InfraredSolarModules",
            "image_directory_path": "dataset/InfraredSolarModules/extracted/InfraredSolarModules/images",
            "annotation_file_path": "dataset/InfraredSolarModules/extracted/InfraredSolarModules/module_metadata.json",
            "expected_archive_sha256": archive_sha,
            "expected_dimensions": {"width": 24, "height": 40},
            "expected_channels": 1,
            "color_mode": "grayscale",
            "expected_image_format": "JPEG",
            "bit_depth": 8,
            "expected_dtype": "uint8",
            "expected_image_count": 20000,
            "expected_annotation_count": 20000,
            "expected_normal_count": 10000,
            "expected_anomaly_count": 10000,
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
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    return tmp_dir, cfg_path, archive_sha


class TestPhase41DatasetAcquisition(unittest.TestCase):
    def test_01_valid_configuration_loading_and_relative_resolution(self) -> None:
        validator = ConfigurationValidator(project_root=PROJECT_ROOT)
        cfg = validator.load_acquisition_config()
        self.assertEqual(cfg.dataset_name, "InfraredSolarModules")
        self.assertEqual(cfg.expected_width, 24)
        self.assertEqual(cfg.expected_height, 40)
        self.assertEqual(cfg.expected_channels, 1)
        self.assertEqual(cfg.expected_archive_sha256, EXPECTED_REAL_SHA256)
        self.assertTrue(cfg.read_only_original_policy)
        resolved = resolve_relative_to_root(PROJECT_ROOT, "dataset/InfraredSolarModules", "test")
        self.assertEqual(resolved, (PROJECT_ROOT / "dataset" / "InfraredSolarModules").resolve())

    def test_02_missing_and_invalid_configurations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            validator = ConfigurationValidator(project_root=tmp_path)
            with self.assertRaises(ConfigurationError):
                validator.load_acquisition_config(tmp_path / "does_not_exist.yaml")

            _, cfg_path, _ = _build_temp_dataset_workspace(tmp_path)
            bad_cases = [
                ("expected_channels", 3),
                ("expected_archive_sha256", "not_a_valid_sha"),
                ("read_only_original_policy", False),
                ("expected_normal_count", 9000),
                ("expected_dtype", "float32"),
            ]
            base_dict = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            for key, bad_val in bad_cases:
                mutated = json.loads(json.dumps(base_dict))
                mutated["dataset_acquisition"][key] = bad_val
                bad_cfg_file = tmp_path / f"bad_{key}.yaml"
                bad_cfg_file.write_text(yaml.safe_dump(mutated), encoding="utf-8")
                with self.assertRaises(ConfigurationError):
                    validator.load_acquisition_config(bad_cfg_file)

    def test_03_phase_guard_subphase_restrictions(self) -> None:
        assert_phase_approved("1")
        assert_phase_approved("3")
        assert_phase_approved("4.1")
        assert_phase_approved(4.1)
        assert_phase_approved("4.2")
        assert_phase_approved("4.3")
        assert_phase_approved("4.4")
        assert_phase_approved("4.5")
        assert_phase_approved("4.9")
        for locked in ["4", 4, "5", "6", "13"]:
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked)

    def test_04_discovery_and_checksum_negative_cases_using_temp_fixtures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root, cfg_path, valid_sha = _build_temp_dataset_workspace(Path(tmp))
            dal = DALCore(project_root=tmp_root)

            # Valid baseline on temp fixture
            ok_res = dal.run_acquisition(config_path=cfg_path)
            self.assertEqual(ok_res.dataset_availability_status, "AVAILABLE_AND_VERIFIED")
            self.assertEqual(ok_res.checksum_verification_status, "VERIFIED")

            # Invalid SHA-256 detection
            bad_sha_report = verify_archive_checksum(
                discover_archive(tmp_root / "dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip"),
                "0" * 64,
            )
            self.assertFalse(bad_sha_report.checksum_matched)
            self.assertEqual(bad_sha_report.status, "FAILED_CHECKSUM_MISMATCH")

            # Missing annotation file
            ann_file = tmp_root / "dataset/InfraredSolarModules/extracted/InfraredSolarModules/module_metadata.json"
            ann_file.unlink()
            res_no_ann = dal.run_acquisition(config_path=cfg_path)
            self.assertEqual(res_no_ann.dataset_availability_status, "UNAVAILABLE_OR_INVALID")
            self.assertTrue(any("Annotation file missing" in e for e in res_no_ann.errors))

            # Missing image directory
            img_dir = tmp_root / "dataset/InfraredSolarModules/extracted/InfraredSolarModules/images"
            for f in img_dir.iterdir():
                f.unlink()
            img_dir.rmdir()
            res_no_img = dal.run_acquisition(config_path=cfg_path)
            self.assertTrue(any("Image directory missing" in e for e in res_no_img.errors))

            # Missing archive
            archive_file = tmp_root / "dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip"
            archive_file.unlink()
            res_no_zip = dal.run_acquisition(config_path=cfg_path)
            self.assertEqual(res_no_zip.checksum_verification_status, "FAILED_ARCHIVE_UNAVAILABLE")

            # Missing dataset directory
            local_missing = discover_local_dataset(tmp_root / "dataset/NonExistent")
            self.assertFalse(local_missing.is_available)
            self.assertTrue(local_missing.errors)

    def test_05_real_dataset_dal_orchestration_read_only_and_cli(self) -> None:
        # Read-only pre-check of zip mtime & size
        zip_path = PROJECT_ROOT / "dataset" / "InfraredSolarModules" / "2020-02-14_InfraredSolarModules.zip"
        before_stat = zip_path.stat()

        dal = DALCore(project_root=PROJECT_ROOT)
        result = dal.run_acquisition()
        self.assertEqual(result.dataset_name, "InfraredSolarModules")
        self.assertEqual(result.dataset_availability_status, "AVAILABLE_AND_VERIFIED")
        self.assertEqual(result.checksum_verification_status, "VERIFIED")
        self.assertEqual(result.archive_sha256, EXPECTED_REAL_SHA256)
        self.assertTrue(result.read_only_status)
        self.assertEqual(result.errors, [])

        after_stat = zip_path.stat()
        self.assertEqual(before_stat.st_mtime_ns, after_stat.st_mtime_ns)
        self.assertEqual(before_stat.st_size, after_stat.st_size)

        # Verify downstream DAL stages stay locked
        with self.assertRaises(PhaseLockError):
            dal.execute_placeholder()

        # Verify CLI execution: authorized verify-acquisition returns 0; locked modes return 2
        rc_ok = RUN.main(["--mode", "verify-acquisition", "--config", "Configuration/base_config.yaml"])
        self.assertEqual(rc_ok, 0)

        rc_locked_prep = RUN.main(["--mode", "prepare-data"])
        self.assertEqual(rc_locked_prep, 2)

        rc_locked_exp = RUN.main(["--mode", "experiment", "--experiment", "E1"])
        self.assertEqual(rc_locked_exp, 2)

        # Verify CLI fails safely on invalid temp config path
        rc_missing_cfg = RUN.main(["--mode", "verify-acquisition", "--config", "Configuration/missing_cfg.yaml"])
        self.assertNotEqual(rc_missing_cfg, 0)


if __name__ == "__main__":
    unittest.main()
