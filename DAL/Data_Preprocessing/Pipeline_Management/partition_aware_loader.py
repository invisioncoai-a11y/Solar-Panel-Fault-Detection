"""Partition-aware lazy image loader respecting TestSetLock and CV fit boundaries."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

from Contracts.dataset_contracts import DatasetAcquisitionConfig
from Contracts.feature_contracts import PartitionSampleRef, PreprocessingConfig
from DAL.Data_Splitting.test_set_guard import (
    FORBIDDEN_TEST_OPERATIONS,
    assert_test_set_protected,
)
from DAL.Dataset_Loading.image_loader import load_native_image
from Utilities.hashing import compute_bytes_sha256, compute_canonical_json_sha256, compute_file_sha256


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_sha256_token(path: Path) -> str:
    txt = path.read_text(encoding="utf-8").strip()
    return txt.split()[0].lower() if txt else ""


@dataclass(frozen=True)
class LoadedPartitionBundle:
    """Verified upstream fingerprints, authorized sample refs, and test-lock audit metadata."""

    source_fingerprints: Dict[str, str]
    residual_diagnostics_rows: List[Dict[str, str]]
    train_refs: List[PartitionSampleRef]
    validation_refs: List[PartitionSampleRef]
    test_sample_ids: List[str]
    cv_fold_train_ids: Dict[int, Set[str]]
    cv_fold_val_ids: Dict[int, Set[str]]
    test_access_audit: Dict[str, Any]


class PartitionAwareLoader:
    """Provides leakage-safe lazy loading strictly for authorized train/validation partitions."""

    def __init__(
        self,
        acq_config: DatasetAcquisitionConfig,
        pre_config: PreprocessingConfig,
    ) -> None:
        self.acq_config = acq_config
        self.pre_config = pre_config
        self.project_root = Path(pre_config.project_root).resolve()
        self.extracted_root = (self.project_root / acq_config.extracted_dataset_path).resolve()
        self.bundle: Optional[LoadedPartitionBundle] = None

    def validate_and_load_manifests(self) -> LoadedPartitionBundle:
        """Verify Phase 4.7-4.9 source fingerprints and load authorized partition manifests (zero test JPEGs)."""
        vdir = Path(self.pre_config.source_version_dir).resolve()
        sdir = Path(self.pre_config.source_split_dir).resolve()
        cvdir = Path(self.pre_config.source_cv_dir).resolve()
        fnd_dir = (self.project_root / "dataset" / "processed" / "foundation_verification").resolve()

        ver_fp = _read_sha256_token(vdir / "dataset_version_fingerprint.sha256")
        split_fp = _read_sha256_token(sdir / "split_fingerprint.sha256")
        cv_fp = _read_sha256_token(cvdir / "cv_fingerprint.sha256")
        fnd_fp = _read_sha256_token(fnd_dir / "foundation_fingerprint.sha256")

        mismatches: List[str] = []
        for label, actual, expected in (
            ("dataset_version_fingerprint", ver_fp, self.pre_config.expected_dataset_version_fingerprint),
            ("split_fingerprint", split_fp, self.pre_config.expected_split_fingerprint),
            ("cv_fingerprint", cv_fp, self.pre_config.expected_cv_fingerprint),
            ("foundation_fingerprint", fnd_fp, self.pre_config.expected_foundation_fingerprint),
        ):
            if actual != expected.lower():
                mismatches.append(f"{label}: actual='{actual}' != expected='{expected}'")
        if mismatches:
            raise RuntimeError("Phase 5.1 source fingerprint verification failed: " + "; ".join(mismatches))

        residual_rows = _read_csv_rows(sdir / "residual_similarity_diagnostics.csv")
        train_rows = _read_csv_rows(sdir / "train_manifest.csv")
        val_rows = _read_csv_rows(sdir / "validation_manifest.csv")
        test_rows = _read_csv_rows(sdir / "test_manifest.csv")

        def _to_refs(rows: List[Dict[str, str]], part: str) -> List[PartitionSampleRef]:
            refs: List[PartitionSampleRef] = []
            for r in rows:
                if r.get("partition", "").strip() != part:
                    raise ValueError(f"Row '{r.get('original_sample_id')}' has partition '{r.get('partition')}' != '{part}'.")
                rel_fp = r["original_filepath"].strip()
                resolved_img = (self.extracted_root / rel_fp).resolve()
                refs.append(
                    PartitionSampleRef(
                        original_sample_id=r["original_sample_id"].strip(),
                        original_image_id=r["original_image_id"].strip(),
                        original_filepath=rel_fp,
                        original_class_name=r["original_class_name"].strip(),
                        multiclass_label_id=int(r["multiclass_label_id"]),
                        binary_label_id=int(r["binary_label_id"]),
                        similarity_group_id=r["similarity_group_id"].strip(),
                        partition=part,
                        expected_width=int(r["width"]),
                        expected_height=int(r["height"]),
                        expected_channels=int(r["channels"]),
                        expected_dtype=r["dtype"].strip(),
                        expected_file_sha256=r["file_sha256"].strip().lower(),
                        expected_pixel_sha256=r["pixel_sha256"].strip().lower(),
                        resolved_image_path=str(resolved_img),
                    )
                )
            return refs

        train_refs = _to_refs(train_rows, "train")
        val_refs = _to_refs(val_rows, "validation")
        test_sample_ids = sorted(r["original_sample_id"].strip() for r in test_rows)

        # Administrative verification ONLY of locked test manifest & TestSetLock (zero test image opens!)
        lock_path = sdir / "test_set_lock.json"
        lock_obj = json.loads(lock_path.read_text(encoding="utf-8"))
        recomputed_test_sha = compute_canonical_json_sha256({"test_sample_ids": test_sample_ids})
        lock_hash_ok = (
            bool(lock_obj.get("locked", False))
            and recomputed_test_sha == str(lock_obj.get("test_sample_ids_sha256", "")).lower()
            and int(lock_obj.get("test_sample_count", -1)) == len(test_sample_ids)
        )

        # Verify TestSetLock rejects direct fitting on split_dir and rejects overlap with test IDs
        lock_blocks_ops = True
        for op in (FORBIDDEN_TEST_OPERATIONS[0], FORBIDDEN_TEST_OPERATIONS[1]):
            try:
                assert_test_set_protected(op, split_dir=sdir)
                lock_blocks_ops = False
            except PermissionError:
                pass
        try:
            assert_test_set_protected(
                "preprocessing_parameter_fitting",
                candidate_sample_ids=test_sample_ids[:1],
                test_sample_ids=test_sample_ids,
            )
            lock_blocks_ops = False
        except PermissionError:
            pass

        # Load CV fold ID boundaries strictly from persisted CV manifests
        cv_fold_train_ids: Dict[int, Set[str]] = {}
        cv_fold_val_ids: Dict[int, Set[str]] = {}
        for fold_dir in sorted(cvdir.glob("fold_*")):
            if not fold_dir.is_dir():
                continue
            try:
                fid = int(fold_dir.name.split("_")[1])
            except (IndexError, ValueError):
                continue
            ftr = _read_csv_rows(fold_dir / "fold_train_manifest.csv")
            fva = _read_csv_rows(fold_dir / "fold_val_manifest.csv")
            cv_fold_train_ids[fid] = {r["original_sample_id"].strip() for r in ftr}
            cv_fold_val_ids[fid] = {r["original_sample_id"].strip() for r in fva}

        self.bundle = LoadedPartitionBundle(
            source_fingerprints={
                "dataset_version_fingerprint": ver_fp,
                "split_fingerprint": split_fp,
                "cv_fingerprint": cv_fp,
                "foundation_fingerprint": fnd_fp,
            },
            residual_diagnostics_rows=residual_rows,
            train_refs=train_refs,
            validation_refs=val_refs,
            test_sample_ids=test_sample_ids,
            cv_fold_train_ids=cv_fold_train_ids,
            cv_fold_val_ids=cv_fold_val_ids,
            test_access_audit={
                "test_partition_enabled_in_config": self.pre_config.test_partition_enabled,
                "test_sample_count": len(test_sample_ids),
                "test_sample_ids_sha256": recomputed_test_sha,
                "test_set_lock_active": bool(lock_obj.get("locked", False)),
                "test_lock_hash_verified": lock_hash_ok,
                "test_lock_blocks_fitting": lock_blocks_ops,
                "test_images_opened": 0,
                "test_images_preprocessed": 0,
                "test_cache_written": False,
                "passed": (
                    (not self.pre_config.test_partition_enabled)
                    and lock_hash_ok
                    and lock_blocks_ops
                ),
            },
        )
        return self.bundle

    def iter_partition_samples(
        self, partition: str
    ) -> Iterator[Tuple[PartitionSampleRef, np.ndarray]]:
        """Lazily yield `(ref, uint8_array)` for authorized `train` or `validation`; block `test`."""
        part = partition.strip().lower()
        if part == "test":
            raise PermissionError(
                "TestSetLock violation: loading raw test-set pixel arrays for preprocessing is blocked in Phase 5.1."
            )
        if self.bundle is None:
            self.validate_and_load_manifests()
        assert self.bundle is not None

        if part == "train":
            if not self.pre_config.train_partition_enabled:
                raise PermissionError("Partition 'train' is disabled in preprocessing configuration.")
            refs = self.bundle.train_refs
        elif part == "validation":
            if not self.pre_config.validation_partition_enabled:
                raise PermissionError("Partition 'validation' is disabled in preprocessing configuration.")
            refs = self.bundle.validation_refs
        else:
            raise ValueError(f"Unsupported partition '{partition}'; expected 'train', 'validation', or 'test'.")

        for ref in refs:
            img_path = Path(ref.resolved_image_path)
            if self.pre_config.strict_integrity_verification:
                fsha = compute_file_sha256(img_path)
                if fsha != ref.expected_file_sha256:
                    raise RuntimeError(
                        f"Source JPEG integrity mismatch for {ref.original_sample_id}: {fsha} != {ref.expected_file_sha256}"
                    )
            loaded = load_native_image(img_path)
            if not loaded.decoded_ok or loaded.array is None:
                raise RuntimeError(f"Failed decoding image for {ref.original_sample_id}: {loaded.errors}")
            if self.pre_config.strict_integrity_verification:
                psha = compute_bytes_sha256(loaded.array.tobytes(order="C"))
                if psha != ref.expected_pixel_sha256:
                    raise RuntimeError(
                        f"Source pixel SHA-256 mismatch for {ref.original_sample_id}: {psha} != {ref.expected_pixel_sha256}"
                    )
            yield ref, loaded.array
