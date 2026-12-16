"""Phase 4.2 Unit & Integration Tests for Metadata Loading, Native Image Inspection,
Immutable Manifest Generation, Archive Integrity Comparison, DALCore, and CLI."""

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image
import yaml

from DAL.Dataset_Loading.annotation_mapper import map_annotations_to_images
from DAL.Dataset_Loading.annotation_parser import parse_annotations
from DAL.Dataset_Loading.image_loader import load_native_image
from DAL.Dataset_Loading.image_path_resolver import resolve_safe_image_path
from DAL.Dataset_Loading.label_encoder import encode_binary_label, encode_multiclass_label
from DAL.Dataset_Loading.manifest_repository import IncompatibleManifestError
from DAL.Dataset_Loading.metadata_loader import (
    load_raw_metadata,
    verify_extracted_against_archive,
)
from DAL.dal_core import DALCore
import RUN
from Utilities.hashing import compute_bytes_sha256, compute_file_sha256
from Utilities.phase_guard import PhaseLockError, assert_phase_approved


def _make_gray_jpeg_bytes(arr_2d: np.ndarray) -> bytes:
    """Encode a 2D uint8 (40, 24) array to temporary JPEG bytes."""
    import io
    buf = io.BytesIO()
    Image.fromarray(arr_2d, mode="L").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _create_temp_phase42_workspace(
    tmp_dir: Path,
    metadata_bytes: bytes | None = None,
    archive_metadata_bytes: bytes | None = None,
    images_map: dict[str, bytes] | None = None,
) -> tuple[Path, Path]:
    """Create an isolated temporary project tree with matching ZIP and extracted files."""
    cfg_dir = tmp_dir / "Configuration"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ds_root = tmp_dir / "dataset" / "InfraredSolarModules"
    ext_root = ds_root / "extracted" / "InfraredSolarModules"
    img_dir = ext_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if images_map is None:
        arr0 = np.full((40, 24), 120, dtype=np.uint8)
        arr1 = np.full((40, 24), 210, dtype=np.uint8)
        images_map = {
            "0.jpg": _make_gray_jpeg_bytes(arr0),
            "1.jpg": _make_gray_jpeg_bytes(arr1),
        }

    for fname, raw_bytes in images_map.items():
        (img_dir / fname).write_bytes(raw_bytes)

    if metadata_bytes is None:
        metadata_obj = {
            "0": {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"},
            "1": {"image_filepath": "images/1.jpg", "anomaly_class": "No-Anomaly"},
        }
        metadata_bytes = json.dumps(metadata_obj).encode("utf-8")

    ann_path = ext_root / "module_metadata.json"
    ann_path.write_bytes(metadata_bytes)

    zip_meta = archive_metadata_bytes if archive_metadata_bytes is not None else metadata_bytes
    archive_path = ds_root / "2020-02-14_InfraredSolarModules.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("InfraredSolarModules/module_metadata.json", zip_meta)
        for fname, raw_bytes in images_map.items():
            zf.writestr(f"InfraredSolarModules/images/{fname}", raw_bytes)

    (ds_root / "README.md").write_text("temp", encoding="utf-8")
    (ds_root / "LICENSE").write_text("temp", encoding="utf-8")
    archive_sha = compute_file_sha256(archive_path)

    cfg_path = cfg_dir / "base_config.yaml"
    cfg_data = {
        "project_name": "TempPhase42Test",
        "current_phase": "4.2",
        "approved_phases": ["1", "2", "3", "4.1", "4.2"],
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
            "expected_image_count": 2,
            "expected_annotation_count": 2,
            "expected_normal_count": 1,
            "expected_anomaly_count": 1,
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
            "expected_class_counts": {"Cell": 1, "No-Anomaly": 1},
            "known_limitations": ["Temp fixture limitation"],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    return tmp_dir, cfg_path


class TestPhase42DatasetLoading(unittest.TestCase):
    def test_01_metadata_json_parsing_malformed_duplicate_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            bad_json = p / "bad.json"
            bad_json.write_text("{not-valid", encoding="utf-8")
            res_bad = load_raw_metadata(bad_json)
            self.assertTrue(any("Malformed JSON" in e for e in res_bad.errors))

            dup_json = p / "dup.json"
            dup_json.write_text(
                '{"0": {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"}, '
                '"0": {"image_filepath": "images/0.jpg", "anomaly_class": "Diode"}}',
                encoding="utf-8",
            )
            res_dup = load_raw_metadata(dup_json)
            self.assertEqual(res_dup.duplicate_json_keys, ["0"])
            self.assertTrue(res_dup.errors)

            parsed = parse_annotations(
                {
                    "0": {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"},
                    "1": {"anomaly_class": "Cell"},  # missing filepath
                    "2": "not-a-dict",  # invalid record type
                    "3": {"image_filepath": "images/3.jpg", "anomaly_class": "MadeUpFault", "extra": 1},
                },
                allowed_classes=["Cell", "No-Anomaly"],
            )
            self.assertEqual(parsed.total_records, 4)
            self.assertEqual(parsed.valid_records, 1)
            self.assertEqual(parsed.invalid_records, 3)
            self.assertEqual(parsed.unexpected_fields_seen, ["extra"])

    def test_02_path_traversal_unannotated_and_missing_image_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ext_root = root / "extracted"
            img_dir = ext_root / "images"
            img_dir.mkdir(parents=True)
            (img_dir / "0.jpg").write_bytes(b"fake")
            (img_dir / "999.jpg").write_bytes(b"unannotated")

            trav = resolve_safe_image_path(ext_root, img_dir, "../../etc/passwd", "0")
            self.assertFalse(trav.path_valid)
            self.assertTrue(any(".." in e for e in trav.errors))

            bad_rel = resolve_safe_image_path(ext_root, img_dir, "C:\\abs\\0.jpg", "0")
            self.assertFalse(bad_rel.path_valid)

            parsed = parse_annotations(
                {
                    "0": {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"},
                    "1": {"image_filepath": "images/1.jpg", "anomaly_class": "Cell"},
                },
                allowed_classes=["Cell"],
            )
            mapping = map_annotations_to_images(parsed, ext_root, img_dir)
            self.assertEqual(mapping.annotations_without_images, ["1"])
            self.assertEqual(mapping.images_without_annotations, ["images/999.jpg"])

    def test_03_native_image_loader_and_invalid_image_properties(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            # Valid native grayscale 24x40 (H=40, W=24)
            arr = (np.arange(960) % 256).astype(np.uint8).reshape(40, 24)
            valid_jpg = p / "valid.jpg"
            Image.fromarray(arr, mode="L").save(valid_jpg, format="JPEG", quality=95)
            loaded = load_native_image(valid_jpg)
            self.assertTrue(loaded.decoded_ok)
            self.assertEqual(loaded.array.shape, (40, 24))
            self.assertEqual(loaded.channels, 1)
            self.assertEqual(loaded.color_mode, "L")
            self.assertEqual(loaded.dtype, "uint8")
            self.assertEqual(loaded.bit_depth, 8)
            # Exact pixel identity check against uncompressed buffer hash
            expected_reloaded = np.asarray(Image.open(valid_jpg))
            self.assertEqual(
                compute_bytes_sha256(np.ascontiguousarray(loaded.array).tobytes()),
                compute_bytes_sha256(expected_reloaded.tobytes()),
            )

            # Corrupt file
            corrupt = p / "corrupt.jpg"
            corrupt.write_bytes(b"NOT_A_JPEG")
            self.assertFalse(load_native_image(corrupt).decoded_ok)

            # RGB & wrong dimension test through full DAL pipeline
            rgb_arr = np.zeros((32, 32, 3), dtype=np.uint8)
            import io
            rgb_buf = io.BytesIO()
            Image.fromarray(rgb_arr, mode="RGB").save(rgb_buf, format="JPEG")
            png16_buf = io.BytesIO()
            Image.fromarray(np.zeros((40, 24), dtype=np.uint16)).save(png16_buf, format="PNG")

            ws_root, cfg_path = _create_temp_phase42_workspace(
                p / "ws",
                images_map={"0.jpg": rgb_buf.getvalue(), "1.jpg": png16_buf.getvalue()},
            )
            res = DALCore(project_root=ws_root).run_dataset_loading(config_path=cfg_path)
            self.assertEqual(res.status, "COMPLETED_WITH_VALIDATION_ERRORS")
            self.assertEqual(res.valid_images, 0)
            self.assertTrue(any("Unexpected dimensions" in e for e in res.errors))
            self.assertTrue(any("Unexpected channels/mode" in e for e in res.errors))
            self.assertTrue(any("Unexpected dtype/depth" in e or "Unexpected format" in e for e in res.errors))

    def test_04_deterministic_encoding_manifest_fingerprint_and_overwrite_guard(self) -> None:
        self.assertEqual(encode_multiclass_label("Cell"), 0)
        self.assertEqual(encode_multiclass_label("No-Anomaly"), 11)
        self.assertEqual(encode_binary_label("No-Anomaly"), 0)
        self.assertEqual(encode_binary_label("Diode-Multi"), 1)

        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            arr0 = np.full((40, 24), 75, dtype=np.uint8)
            arr1 = np.full((40, 24), 190, dtype=np.uint8)
            imgs = {"0.jpg": _make_gray_jpeg_bytes(arr0), "1.jpg": _make_gray_jpeg_bytes(arr1)}
            meta = json.dumps({
                "0": {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"},
                "1": {"image_filepath": "images/1.jpg", "anomaly_class": "No-Anomaly"},
            }).encode("utf-8")

            r1, c1 = _create_temp_phase42_workspace(Path(t1), metadata_bytes=meta, images_map=imgs)
            r2, c2 = _create_temp_phase42_workspace(Path(t2), metadata_bytes=meta, images_map=imgs)
            res1 = DALCore(project_root=r1).run_dataset_loading(config_path=c1)
            res2 = DALCore(project_root=r2).run_dataset_loading(config_path=c2)

            self.assertEqual(res1.status, "COMPLETED_AND_VERIFIED")
            self.assertEqual(res1.manifest_fingerprint, res2.manifest_fingerprint)
            self.assertEqual(len(res1.generated_artifacts), 8)

            # Verify overwrite guard rejects incompatible schema version change
            raw_cfg = yaml.safe_load(c1.read_text(encoding="utf-8"))
            raw_cfg["dataset_loading"]["manifest_schema_version"] = "2.0.0"
            incompat_cfg = r1 / "Configuration" / "incompat.yaml"
            incompat_cfg.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")
            res_incompat = DALCore(project_root=r1).run_dataset_loading(config_path=incompat_cfg)
            self.assertTrue(any("Refusing silent overwrite" in e for e in res_incompat.errors))

    def test_05_archive_member_comparison_and_semantic_diff_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            meta_disk = b'{"0": {"image_filepath": "images/0.jpg", "anomaly_class": "Cell"}, "1": {"image_filepath": "images/1.jpg", "anomaly_class": "No-Anomaly"}}'
            meta_zip_equiv = b'{"0":{"image_filepath":"images/0.jpg","anomaly_class":"Cell"},"1":{"image_filepath":"images/1.jpg","anomaly_class":"No-Anomaly"}}'
            root_eq, cfg_eq = _create_temp_phase42_workspace(
                Path(tmp) / "equiv", metadata_bytes=meta_disk, archive_metadata_bytes=meta_zip_equiv
            )
            rep_eq = verify_extracted_against_archive(
                root_eq / "dataset/InfraredSolarModules/2020-02-14_InfraredSolarModules.zip",
                root_eq / "dataset/InfraredSolarModules/extracted/InfraredSolarModules",
                root_eq / "dataset/InfraredSolarModules/extracted/InfraredSolarModules/module_metadata.json",
            )
            self.assertEqual(rep_eq.comparison_outcome, "SEMANTICALLY_EQUIVALENT_BYTE_DIFFERENT")

            meta_zip_diff = b'{"0": {"image_filepath": "images/0.jpg", "anomaly_class": "Diode"}, "1": {"image_filepath": "images/1.jpg", "anomaly_class": "No-Anomaly"}}'
            root_df, cfg_df = _create_temp_phase42_workspace(
                Path(tmp) / "diff", metadata_bytes=meta_disk, archive_metadata_bytes=meta_zip_diff
            )
            res_stop = DALCore(project_root=root_df).run_dataset_loading(config_path=cfg_df)
            self.assertEqual(res_stop.status, "FAILED")
            self.assertEqual(res_stop.annotation_integrity_status, "SEMANTICALLY_DIFFERENT")
            self.assertEqual(res_stop.generated_artifacts, [])

    def test_06_phase_guard_and_cli_execution(self) -> None:
        assert_phase_approved("4.2")
        assert_phase_approved("4.3")
        assert_phase_approved("4.4")
        assert_phase_approved("4.5")
        assert_phase_approved("4.9")
        for locked in ["4", "5", "6", "13"]:
            with self.assertRaises(PhaseLockError):
                assert_phase_approved(locked)

        with tempfile.TemporaryDirectory() as tmp:
            ws_root, cfg_path = _create_temp_phase42_workspace(Path(tmp))
            rc_ok = RUN.main([
                "--mode", "load-dataset",
                "--config", str(cfg_path),
                "--project-root", str(ws_root),
            ])
            self.assertEqual(rc_ok, 0)

            rc_locked = RUN.main(["--mode", "prepare-data"])
            self.assertEqual(rc_locked, 2)

            rc_missing = RUN.main([
                "--mode", "load-dataset",
                "--config", "Configuration/nonexistent.yaml",
                "--project-root", str(ws_root),
            ])
            self.assertEqual(rc_missing, 2)


if __name__ == "__main__":
    unittest.main()
