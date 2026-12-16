"""Permanent Tier-2 Leakage Prevention & Split Invariant Verification Tests."""

import csv
import json
from pathlib import Path
import unittest

from DAL.Data_Splitting.test_set_guard import FORBIDDEN_TEST_OPERATIONS, assert_test_set_protected
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.phase_guard import PhaseLockError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestDALLleakageInvariants(unittest.TestCase):
    """Verify strict data leakage prevention, CV fold isolation, and TestSetLock invariants."""

    def test_01_test_set_lock_blocks_all_pre_eval_leakage_operations(self) -> None:
        for op in FORBIDDEN_TEST_OPERATIONS:
            with self.assertRaises(PermissionError, msg=f"Operation '{op}' was not blocked"):
                assert_test_set_protected(
                    op,
                    candidate_sample_ids=["ISM_00001"],
                    test_sample_ids=["ISM_00001"],
                )
        with self.assertRaises(PhaseLockError):
            assert_test_set_protected("final_test_evaluation")

    def test_02_real_materialized_clean_version_and_splits_invariants_if_present(self) -> None:
        """Audit actual dataset/processed/clean_19972 and splits when materialized."""
        clean_dir = PROJECT_ROOT / "dataset" / "processed" / "clean_19972"
        split_dir = (
            PROJECT_ROOT
            / "dataset"
            / "processed"
            / "splits"
            / "clean_19972_group_stratified_70_15_15_seed42_v1"
        )
        if not (clean_dir.is_dir() and split_dir.is_dir()):
            return

        # 1. Zero copied image files inside clean_19972 or splits (outside visualizations/)
        for root_dir in (clean_dir, split_dir):
            for p in root_dir.rglob("*"):
                if not p.is_file():
                    continue
                rel = p.relative_to(root_dir).as_posix()
                if rel.startswith("visualizations/"):
                    continue
                self.assertNotIn(p.suffix.lower(), {".jpg", ".jpeg", ".png", ".bmp"})

        def _load(p: Path) -> list[dict[str, str]]:
            with p.open("r", encoding="utf-8", newline="") as handle:
                return list(csv.DictReader(handle))

        clean_rows = _load(clean_dir / "dataset_manifest.csv")
        excl_rows = _load(clean_dir / "exclusion_lineage.csv")
        train_rows = _load(split_dir / "train_manifest.csv")
        val_rows = _load(split_dir / "validation_manifest.csv")
        test_rows = _load(split_dir / "test_manifest.csv")

        self.assertEqual(len(clean_rows), 19972)
        self.assertEqual(len(excl_rows), 28)
        self.assertEqual(len(train_rows) + len(val_rows) + len(test_rows), 19972)

        # Zero excluded samples anywhere in clean or splits
        excl_ids = {r["original_sample_id"] for r in excl_rows}
        for part_rows in (clean_rows, train_rows, val_rows, test_rows):
            self.assertFalse(any(r["original_sample_id"] in excl_ids for r in part_rows))

        # Strict disjointness on sample_id, image_id, file_sha256, pixel_sha256, similarity_group_id
        for key in ("original_sample_id", "original_image_id", "file_sha256", "pixel_sha256", "similarity_group_id"):
            tr = {r[key] for r in train_rows}
            va = {r[key] for r in val_rows}
            te = {r[key] for r in test_rows}
            self.assertEqual(len(tr & va), 0, f"Train/Val overlap on {key}")
            self.assertEqual(len(tr & te), 0, f"Train/Test overlap on {key}")
            self.assertEqual(len(va & te), 0, f"Val/Test overlap on {key}")

        # Verify 5-fold CV strictly uses outer train only and keeps groups isolated
        train_ids = {r["original_sample_id"] for r in train_rows}
        cv_val_union: set[str] = set()
        for fold in range(1, 6):
            fdir = split_dir / "cross_validation" / f"fold_{fold:02d}"
            ftr = _load(fdir / "fold_train_manifest.csv")
            fva = _load(fdir / "fold_val_manifest.csv")
            ftr_ids = {r["original_sample_id"] for r in ftr}
            fva_ids = {r["original_sample_id"] for r in fva}
            ftr_grps = {r["similarity_group_id"] for r in ftr}
            fva_grps = {r["similarity_group_id"] for r in fva}
            self.assertEqual(len(ftr_ids & fva_ids), 0)
            self.assertEqual(len(ftr_grps & fva_grps), 0)
            self.assertEqual(ftr_ids | fva_ids, train_ids)
            cv_val_union |= fva_ids
        self.assertEqual(cv_val_union, train_ids)

        # Verify TestSetLock hash and directory lock enforcement
        lock_obj = json.loads((split_dir / "test_set_lock.json").read_text(encoding="utf-8"))
        self.assertTrue(lock_obj["locked"])
        recomputed = compute_canonical_json_sha256(
            {"test_sample_ids": sorted(r["original_sample_id"].strip() for r in test_rows)}
        )
        self.assertEqual(recomputed, lock_obj["test_sample_ids_sha256"])
        with self.assertRaises(PermissionError):
            assert_test_set_protected("feature_scaler_fitting", split_dir=split_dir)
