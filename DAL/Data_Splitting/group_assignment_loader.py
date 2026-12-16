"""Validated loader reading clean_19972 manifests, groups, exclusions, and near-dup diagnostics."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Set

from Contracts.dataset_contracts import DatasetSplittingConfig
from DAL.Data_Splitting.dataset_split_config import resolve_expected_version_fingerprint


@dataclass(frozen=True)
class LoadedCleanVersionBundle:
    """Immutable Phase 4.7 dataset bundle validated for Phase 4.8 splitting."""

    dataset_version: str
    dataset_version_fingerprint: str
    source_manifest_fingerprint: str
    source_cleaning_policy_fingerprint: str
    source_grouping_fingerprint: str
    clean_rows: List[Dict[str, str]]
    clean_by_sid: Dict[str, Dict[str, str]]
    excluded_rows: List[Dict[str, str]]
    excluded_sample_ids: Set[str]
    similarity_group_rows: List[Dict[str, str]]
    accepted_edge_rows: List[Dict[str, str]]
    near_audit_candidate_rows: List[Dict[str, str]]
    near_audit_dir: Path
    errors: List[str]

    @property
    def valid(self) -> bool:
        return not self.errors


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_clean_version_for_splitting(split_config: DatasetSplittingConfig) -> LoadedCleanVersionBundle:
    """Validate and load `clean_19972` and upstream diagnostic tables cleanly."""
    errors: List[str] = []
    version_fp, src_dir_str = resolve_expected_version_fingerprint(split_config)
    src_dir = Path(src_dir_str)

    required_files = (
        "dataset_manifest.csv",
        "dataset_version_metadata.json",
        "dataset_version_validation.json",
        "exclusion_lineage.csv",
        "similarity_groups.csv",
        "accepted_similarity_edges.csv",
        "source_artifact_fingerprints.json",
    )
    missing = [f for f in required_files if not (src_dir / f).is_file()]
    if missing:
        errors.append(f"Missing required clean_19972 files: {missing}")
        return LoadedCleanVersionBundle(
            split_config.source_dataset_version, "", "", "", "", [], {}, [], set(), [], [], [], src_dir, errors
        )

    meta = json.loads((src_dir / "dataset_version_metadata.json").read_text(encoding="utf-8"))
    val = json.loads((src_dir / "dataset_version_validation.json").read_text(encoding="utf-8"))
    fps = json.loads((src_dir / "source_artifact_fingerprints.json").read_text(encoding="utf-8"))

    if not bool(val.get("passed", False)):
        errors.append("Phase 4.7 dataset_version_validation.json did not pass.")
    if str(meta.get("approved_grouping_policy_name", "")) != split_config.approved_grouping_policy_name:
        errors.append(
            f"Clean version policy '{meta.get('approved_grouping_policy_name')}' != "
            f"configured '{split_config.approved_grouping_policy_name}'."
        )

    clean_rows = _read_csv(src_dir / "dataset_manifest.csv")
    excl_rows = _read_csv(src_dir / "exclusion_lineage.csv")
    grp_rows = _read_csv(src_dir / "similarity_groups.csv")
    edge_rows = _read_csv(src_dir / "accepted_similarity_edges.csv")

    clean_by_sid: Dict[str, Dict[str, str]] = {}
    for row in clean_rows:
        sid = row["original_sample_id"].strip()
        if sid in clean_by_sid:
            errors.append(f"Duplicate sample '{sid}' in clean dataset_manifest.csv.")
        clean_by_sid[sid] = row

    excl_sids = {r["original_sample_id"].strip() for r in excl_rows}
    if excl_sids & set(clean_by_sid.keys()):
        errors.append("Overlap detected between exclusion_lineage.csv and clean dataset_manifest.csv.")

    near_dir = Path(split_config.project_root).resolve() / "dataset" / "processed" / "duplicate_audit" / "original_20000" / "near"
    elig_cand_p = near_dir / "eligible_population_candidate_pairs.csv"
    near_cand_rows = _read_csv(elig_cand_p) if elig_cand_p.is_file() else []

    return LoadedCleanVersionBundle(
        dataset_version=split_config.source_dataset_version,
        dataset_version_fingerprint=version_fp,
        source_manifest_fingerprint=str(fps.get("manifest_fingerprint", "")),
        source_cleaning_policy_fingerprint=str(fps.get("cleaning_policy_fingerprint", "")),
        source_grouping_fingerprint=str(fps.get("candidate_grouping_fingerprint", "")),
        clean_rows=clean_rows,
        clean_by_sid=clean_by_sid,
        excluded_rows=excl_rows,
        excluded_sample_ids=excl_sids,
        similarity_group_rows=grp_rows,
        accepted_edge_rows=edge_rows,
        near_audit_candidate_rows=near_cand_rows,
        near_audit_dir=near_dir,
        errors=errors,
    )
