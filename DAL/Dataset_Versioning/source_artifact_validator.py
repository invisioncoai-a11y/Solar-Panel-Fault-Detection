"""Source validator verifying Phases 4.1-4.6 artifacts and SSIM/grouping invariants prior to Phase 4.7."""

import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetInspectionConfig,
    DatasetSampleRecord,
    DatasetVersioningConfig,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.structural_similarity_metrics import (
    compute_structural_metrics,
)
from DAL.Dataset_Inspection_and_Validation.manifest_validator import (
    validate_and_load_manifest,
)
from Utilities.hashing import compute_canonical_json_sha256


@dataclass(frozen=True)
class LoadedVersioningSources:
    """Validated immutable inputs across Phases 4.1-4.6."""

    samples_original: List[DatasetSampleRecord]
    samples_by_id: Dict[str, DatasetSampleRecord]
    eligible_manifest_rows: List[Dict[str, str]]
    excluded_manifest_rows: List[Dict[str, str]]
    accepted_edge_rows: List[Dict[str, str]]
    similarity_group_rows: List[Dict[str, str]]
    similarity_group_member_rows: List[Dict[str, str]]
    similarity_assignment_rows: List[Dict[str, str]]
    manifest_fingerprint: str
    exact_audit_fingerprint: str
    cleaning_policy_fingerprint: str
    near_audit_fingerprint: str
    candidate_grouping_fingerprint: str
    ssim_math_verified: bool
    errors: List[str]
    warnings: List[str]

    @property
    def valid(self) -> bool:
        return not self.errors


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _verify_ssim_implementation() -> bool:
    """Independently verify Wang et al. SSIM properties (symmetry, constant safety, bounds)."""
    const_a = np.full((40, 24), 100, dtype=np.uint8)
    const_b = np.full((40, 24), 102, dtype=np.uint8)
    sm_same = compute_structural_metrics(const_a, const_a, win_size=7, data_range=255)
    if abs(sm_same.ssim - 1.0) > 1e-6 or abs(sm_same.ncc - 1.0) > 1e-6:
        return False
    sm_const = compute_structural_metrics(const_a, const_b, win_size=7, data_range=255)
    c1 = (0.01 * 255.0) ** 2
    expected = (2.0 * 100.0 * 102.0 + c1) / (100.0 ** 2 + 102.0 ** 2 + c1)
    if abs(sm_const.ssim - expected) > 1e-5 or abs(sm_const.ncc - 0.0) > 1e-6:
        return False
    rng = np.random.default_rng(7)
    x = rng.integers(0, 256, size=(40, 24), dtype=np.uint8)
    y = rng.integers(0, 256, size=(40, 24), dtype=np.uint8)
    sxy = compute_structural_metrics(x, y, win_size=7, data_range=255).ssim
    syx = compute_structural_metrics(y, x, win_size=7, data_range=255).ssim
    return abs(sxy - syx) <= 1e-6 and -1.0 <= sxy <= 1.0


def validate_and_load_versioning_sources(
    acq_config: DatasetAcquisitionConfig,
    insp_config: DatasetInspectionConfig,
    ver_config: DatasetVersioningConfig,
    acq_result: DatasetAcquisitionResult,
) -> LoadedVersioningSources:
    """Load and cryptographically verify all Phase 4.1-4.6 upstream inputs."""
    errors: List[str] = []
    warnings: List[str] = list(acq_result.warnings)

    def _fail(msg: str) -> LoadedVersioningSources:
        errors.append(msg)
        return LoadedVersioningSources(
            [], {}, [], [], [], [], [], [], "", "", "", "", "", False, errors, warnings
        )

    if acq_result.dataset_availability_status != "AVAILABLE_AND_VERIFIED":
        return _fail("Phase 4.1 acquisition prerequisite is not AVAILABLE_AND_VERIFIED.")
    if ver_config.strict_integrity_verification and acq_result.checksum_verification_status != "VERIFIED":
        return _fail(f"Archive checksum status is '{acq_result.checksum_verification_status}'.")

    # 1. Phase 4.2 Manifest
    man_cfg = replace(insp_config, manifest_dir=ver_config.source_manifest_dir)
    man_bundle = validate_and_load_manifest(acq_config=acq_config, insp_config=man_cfg)
    warnings.extend(man_bundle.validation.warnings)
    if not man_bundle.validation.valid:
        errors.extend(man_bundle.validation.errors)
        return LoadedVersioningSources(
            [], {}, [], [], [], [], [], [], "", "", "", "", "", False, errors, warnings
        )
    man_fp = man_bundle.validation.computed_manifest_fingerprint
    if man_fp != ver_config.expected_manifest_fingerprint:
        errors.append(f"Manifest fingerprint mismatch: expected {ver_config.expected_manifest_fingerprint}, got {man_fp}.")

    samples_by_id = {s.sample_id: s for s in man_bundle.samples}

    # 2. Phase 4.4 Exact Duplicate Audit
    exact_dir = Path(ver_config.source_exact_audit_dir).resolve()
    exact_sum_p = exact_dir / "exact_duplicate_summary.json"
    exact_fp_p = exact_dir / "audit_fingerprint.sha256"
    if not exact_sum_p.is_file() or not exact_fp_p.is_file():
        return _fail(f"Missing Phase 4.4 audit artifacts under '{exact_dir}'.")
    exact_sum = json.loads(exact_sum_p.read_text(encoding="utf-8"))
    exact_fp_file = exact_fp_p.read_text(encoding="utf-8").strip().split()[0].lower()
    exact_fp = str(exact_sum.get("audit_fingerprint", "")).strip().lower()
    if exact_fp != exact_fp_file or exact_fp != ver_config.expected_exact_audit_fingerprint:
        errors.append(f"Phase 4.4 exact audit fingerprint mismatch ({exact_fp}).")

    # 3. Phase 4.5 Cleaning Decisions
    clean_dir = Path(ver_config.source_cleaning_decision_dir).resolve()
    clean_sum_p = clean_dir / "duplicate_resolution_summary.json"
    clean_fp_p = clean_dir / "policy_fingerprint.sha256"
    elig_p = clean_dir / "eligible_samples_manifest.csv"
    excl_p = clean_dir / "excluded_samples_manifest.csv"
    clean_val_p = clean_dir / "cleaning_policy_validation.json"
    for p in (clean_sum_p, clean_fp_p, elig_p, excl_p, clean_val_p):
        if not p.is_file():
            return _fail(f"Missing Phase 4.5 artifact: {p}")

    clean_sum = json.loads(clean_sum_p.read_text(encoding="utf-8"))
    clean_val = json.loads(clean_val_p.read_text(encoding="utf-8"))
    clean_fp_file = clean_fp_p.read_text(encoding="utf-8").strip().split()[0].lower()
    clean_fp = str(clean_sum.get("policy_fingerprint", "")).strip().lower()
    if clean_fp != clean_fp_file or clean_fp != ver_config.expected_cleaning_policy_fingerprint:
        errors.append(f"Phase 4.5 cleaning policy fingerprint mismatch ({clean_fp}).")
    if not bool(clean_val.get("passed", False)):
        errors.append("Phase 4.5 cleaning_policy_validation.json did not pass.")

    elig_rows = _read_csv(elig_p)
    excl_rows = _read_csv(excl_p)

    # 4. Phase 4.6 Near-Duplicate & Grouping Audit
    near_dir = Path(ver_config.source_near_audit_dir).resolve()
    near_sum_p = near_dir / "near_duplicate_summary.json"
    near_fp_p = near_dir / "near_duplicate_audit_fingerprint.sha256"
    edges_p = near_dir / "similarity_graph_edges.csv"
    groups_p = near_dir / "candidate_similarity_groups.csv"
    members_p = near_dir / "candidate_group_members.csv"
    asgn_p = near_dir / "candidate_group_assignments.csv"
    grp_val_p = near_dir / "group_consistency_validation.json"
    for p in (near_sum_p, near_fp_p, edges_p, groups_p, members_p, asgn_p, grp_val_p):
        if not p.is_file():
            return _fail(f"Missing Phase 4.6 artifact: {p}")

    near_sum = json.loads(near_sum_p.read_text(encoding="utf-8"))
    grp_val = json.loads(grp_val_p.read_text(encoding="utf-8"))
    near_fp_file = near_fp_p.read_text(encoding="utf-8").strip().split()[0].lower()
    near_fp = str(near_sum.get("near_duplicate_audit_fingerprint", "")).strip().lower()
    grp_fp = str(near_sum.get("candidate_grouping_fingerprint", "")).strip().lower()

    if near_fp != near_fp_file or near_fp != ver_config.expected_near_audit_fingerprint:
        errors.append(f"Phase 4.6 near audit fingerprint mismatch ({near_fp}).")
    if grp_fp != ver_config.expected_candidate_grouping_fingerprint:
        errors.append(f"Phase 4.6 grouping fingerprint mismatch ({grp_fp}).")
    if not bool(grp_val.get("passed", False)):
        errors.append("Phase 4.6 group_consistency_validation.json did not pass.")
    if str(near_sum.get("primary_policy_name", "")) != ver_config.approved_grouping_policy_name:
        errors.append(
            f"Phase 4.6 primary policy '{near_sum.get('primary_policy_name')}' != "
            f"approved '{ver_config.approved_grouping_policy_name}'."
        )

    edge_rows = _read_csv(edges_p)
    group_rows = _read_csv(groups_p)
    member_rows = _read_csv(members_p)
    asgn_rows = _read_csv(asgn_p)

    # Independently recompute candidate_grouping_fingerprint from assignments
    recomputed_grp_fp = compute_canonical_json_sha256({
        "policy_name": ver_config.approved_grouping_policy_name,
        "grouping_policy_version": ver_config.grouping_policy_version,
        "cleaning_policy_fingerprint": clean_fp,
        "assignments": [
            [r["original_sample_id"].strip(), r["similarity_group_id"].strip()] for r in asgn_rows
        ],
    })
    if recomputed_grp_fp != grp_fp:
        errors.append(
            f"Recomputed candidate_grouping_fingerprint ({recomputed_grp_fp}) != stored ({grp_fp})."
        )

    # Verify every accepted edge against conservative_multisignal_v1 rule
    metrics_p = near_dir / "multi_signal_similarity_metrics.csv"
    if not metrics_p.is_file():
        errors.append(f"Missing Phase 4.6 multi_signal_similarity_metrics.csv: {metrics_p}")
    else:
        metrics_by_pair = {r["canonical_pair_id"]: r for r in _read_csv(metrics_p)}
        for er in edge_rows:
            pid = er["canonical_pair_id"].strip()
            mrow = metrics_by_pair.get(pid)
            if mrow is None:
                errors.append(f"Accepted edge '{pid}' missing from multi_signal_similarity_metrics.csv.")
                continue
            rmse = float(mrow["rmse"])
            ssim = float(mrow["ssim"])
            min_h = min(int(mrow["ahash_hamming"]), int(mrow["dhash_hamming"]), int(mrow["phash_hamming"]))
            accepted = rmse <= 2.0 and ssim >= 0.98 and (min_h <= 2 or rmse <= 1.2)
            if not accepted:
                errors.append(
                    f"Accepted edge '{pid}' violates conservative_multisignal_v1 "
                    f"(rmse={rmse}, ssim={ssim}, min_h={min_h})."
                )

    ssim_ok = _verify_ssim_implementation()
    if not ssim_ok:
        errors.append("Custom Wang et al. SSIM mathematical consistency check failed.")

    return LoadedVersioningSources(
        samples_original=man_bundle.samples,
        samples_by_id=samples_by_id,
        eligible_manifest_rows=elig_rows,
        excluded_manifest_rows=excl_rows,
        accepted_edge_rows=edge_rows,
        similarity_group_rows=group_rows,
        similarity_group_member_rows=member_rows,
        similarity_assignment_rows=asgn_rows,
        manifest_fingerprint=man_fp,
        exact_audit_fingerprint=exact_fp,
        cleaning_policy_fingerprint=clean_fp,
        near_audit_fingerprint=near_fp,
        candidate_grouping_fingerprint=grp_fp,
        ssim_math_verified=ssim_ok,
        errors=errors,
        warnings=warnings,
    )
