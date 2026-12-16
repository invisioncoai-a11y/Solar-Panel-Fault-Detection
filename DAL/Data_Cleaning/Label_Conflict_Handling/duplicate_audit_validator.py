"""Read-only validator and loader for Phase 4.2 manifest and Phase 4.4 exact duplicate audit."""

import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Dict, List, Set

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetInspectionConfig,
    DatasetSampleRecord,
    ExactDuplicateResolutionConfig,
    ManifestValidationResult,
    UnifiedExactDuplicateGroup,
)
from DAL.Dataset_Inspection_and_Validation.manifest_validator import (
    validate_and_load_manifest,
)
from Utilities.hashing import compute_canonical_json_sha256

_REQUIRED_AUDIT_FILES = (
    "exact_duplicate_summary.json",
    "binary_duplicate_groups.csv",
    "pixel_duplicate_groups.csv",
    "unified_duplicate_groups.csv",
    "duplicate_group_members.csv",
    "duplicate_pairs.csv",
    "same_class_duplicate_groups.csv",
    "multiclass_label_conflicts.csv",
    "binary_label_conflicts.csv",
    "duplicate_verification_results.csv",
    "audit_fingerprint.sha256",
)


@dataclass(frozen=True)
class LoadedExactAuditBundle:
    """Validated Phase 4.2 manifest and Phase 4.4 exact duplicate audit inputs."""

    manifest_validation: ManifestValidationResult
    samples: List[DatasetSampleRecord]
    samples_by_id: Dict[str, DatasetSampleRecord]
    audit_summary: Dict[str, Any]
    audit_fingerprint: str
    unified_groups: List[UnifiedExactDuplicateGroup]
    group_members_rows: List[Dict[str, str]]
    duplicate_pairs_rows: List[Dict[str, str]]
    same_class_rows: List[Dict[str, str]]
    multiclass_conflict_rows: List[Dict[str, str]]
    binary_conflict_rows: List[Dict[str, str]]
    verification_rows: List[Dict[str, str]]
    verification_evidence_by_group: Dict[str, str]
    errors: List[str]
    warnings: List[str]

    @property
    def valid(self) -> bool:
        return not self.errors and self.manifest_validation.valid


def _parse_bool(val: str) -> bool:
    return str(val).strip().lower() == "true"


def _split_semi(val: str) -> List[str]:
    text = str(val).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def _read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _failed_bundle(
    manifest_val: ManifestValidationResult,
    errors: List[str],
    warnings: List[str],
) -> LoadedExactAuditBundle:
    return LoadedExactAuditBundle(
        manifest_validation=manifest_val,
        samples=[],
        samples_by_id={},
        audit_summary={},
        audit_fingerprint="",
        unified_groups=[],
        group_members_rows=[],
        duplicate_pairs_rows=[],
        same_class_rows=[],
        multiclass_conflict_rows=[],
        binary_conflict_rows=[],
        verification_rows=[],
        verification_evidence_by_group={},
        errors=errors,
        warnings=warnings,
    )


def validate_and_load_exact_audit(
    acq_config: DatasetAcquisitionConfig,
    insp_config: DatasetInspectionConfig,
    res_config: ExactDuplicateResolutionConfig,
    acq_result: DatasetAcquisitionResult,
) -> LoadedExactAuditBundle:
    """Validate immutable manifest, Phase 4.4 audit files, fingerprints, and group consistency."""
    errors: List[str] = []
    warnings: List[str] = list(acq_result.warnings)

    if acq_result.dataset_availability_status != "AVAILABLE_AND_VERIFIED":
        empty_manifest = ManifestValidationResult(
            res_config.input_manifest_dir, False, "", "", "", 0, False, False, False, False,
            False, False, False, "", "", False, False, False, False, [], [],
        )
        errors.extend(acq_result.errors or ["Phase 4.1 acquisition prerequisite is not verified."])
        return _failed_bundle(empty_manifest, errors, warnings)

    if res_config.strict_integrity_verification:
        if acq_result.checksum_verification_status != "VERIFIED":
            errors.append(
                f"Archive checksum verification is '{acq_result.checksum_verification_status}' (expected 'VERIFIED')."
            )
        if not acq_result.read_only_status:
            errors.append("Acquisition read_only_status must be True.")

    manifest_insp_cfg = replace(insp_config, manifest_dir=res_config.input_manifest_dir)
    bundle = validate_and_load_manifest(acq_config=acq_config, insp_config=manifest_insp_cfg)
    manifest_val = bundle.validation
    warnings.extend(manifest_val.warnings)
    if not manifest_val.valid:
        errors.extend(manifest_val.errors)
        return _failed_bundle(manifest_val, errors, warnings)

    if (
        res_config.expected_manifest_fingerprint
        and manifest_val.computed_manifest_fingerprint != res_config.expected_manifest_fingerprint
    ):
        errors.append(
            "Manifest fingerprint mismatch against expected Phase 4.5 configuration: "
            f"expected {res_config.expected_manifest_fingerprint}, got {manifest_val.computed_manifest_fingerprint}"
        )

    audit_dir = Path(res_config.input_duplicate_audit_dir).resolve()
    if not audit_dir.is_dir():
        errors.append(f"Phase 4.4 duplicate audit directory missing: {audit_dir}")
        return _failed_bundle(manifest_val, errors, warnings)

    missing_files = [name for name in _REQUIRED_AUDIT_FILES if not (audit_dir / name).is_file()]
    if missing_files:
        errors.append(f"Missing required Phase 4.4 audit files: {missing_files}")
        return _failed_bundle(manifest_val, errors, warnings)

    with (audit_dir / "exact_duplicate_summary.json").open("r", encoding="utf-8") as handle:
        audit_summary: Dict[str, Any] = json.load(handle)

    fp_text = (audit_dir / "audit_fingerprint.sha256").read_text(encoding="utf-8").strip()
    fp_file_token = fp_text.split()[0].lower() if fp_text else ""
    summary_fp = str(audit_summary.get("audit_fingerprint", "")).strip().lower()

    if not summary_fp or fp_file_token != summary_fp:
        errors.append(
            f"Phase 4.4 audit_fingerprint.sha256 ('{fp_file_token}') does not match "
            f"exact_duplicate_summary.json audit_fingerprint ('{summary_fp}')."
        )

    if (
        res_config.expected_duplicate_audit_fingerprint
        and summary_fp != res_config.expected_duplicate_audit_fingerprint.lower()
    ):
        errors.append(
            "Phase 4.4 audit fingerprint mismatch against configuration: "
            f"expected {res_config.expected_duplicate_audit_fingerprint}, got {summary_fp}"
        )

    if str(audit_summary.get("dataset_version", "")) != res_config.expected_dataset_version:
        errors.append(
            f"Audit dataset_version '{audit_summary.get('dataset_version')}' != "
            f"expected '{res_config.expected_dataset_version}'."
        )

    if str(audit_summary.get("manifest_fingerprint", "")) != manifest_val.computed_manifest_fingerprint:
        errors.append(
            "Phase 4.4 summary manifest_fingerprint does not match validated Phase 4.2 manifest."
        )

    if int(audit_summary.get("total_samples", -1)) != len(bundle.samples):
        errors.append(
            f"Phase 4.4 summary total_samples ({audit_summary.get('total_samples')}) != "
            f"manifest sample count ({len(bundle.samples)})."
        )

    if int(audit_summary.get("verification_failures", -1)) != 0:
        errors.append(
            f"Phase 4.4 exact duplicate audit contains unverified groups: verification_failures="
            f"{audit_summary.get('verification_failures')}."
        )

    unified_rows = _read_csv_rows(audit_dir / "unified_duplicate_groups.csv")
    members_rows = _read_csv_rows(audit_dir / "duplicate_group_members.csv")
    pairs_rows = _read_csv_rows(audit_dir / "duplicate_pairs.csv")
    same_class_rows = _read_csv_rows(audit_dir / "same_class_duplicate_groups.csv")
    multiclass_conflict_rows = _read_csv_rows(audit_dir / "multiclass_label_conflicts.csv")
    binary_conflict_rows = _read_csv_rows(audit_dir / "binary_label_conflicts.csv")
    verification_rows = _read_csv_rows(audit_dir / "duplicate_verification_results.csv")

    samples_by_id = {s.sample_id: s for s in bundle.samples}

    unified_groups: List[UnifiedExactDuplicateGroup] = []
    for row in unified_rows:
        s_ids = _split_semi(row["sample_ids"])
        m_ids = [int(x) for x in _split_semi(row["multiclass_label_ids"])]
        b_ids = [int(x) for x in _split_semi(row["binary_label_ids"])]
        f_shas = sorted({samples_by_id[sid].file_sha256 for sid in s_ids if sid in samples_by_id})
        p_shas = sorted({samples_by_id[sid].pixel_sha256 for sid in s_ids if sid in samples_by_id})
        ug = UnifiedExactDuplicateGroup(
            unified_group_id=row["unified_group_id"].strip(),
            relationship_type=row["relationship_type"].strip(),
            member_count=int(row["member_count"]),
            pair_count=int(row["pair_count"]),
            excess_copy_count=int(row["excess_copy_count"]),
            sample_ids=s_ids,
            original_image_ids=_split_semi(row["original_image_ids"]),
            relative_image_paths=_split_semi(row["relative_image_paths"]),
            original_class_labels=_split_semi(row["original_class_labels"]),
            multiclass_label_ids=m_ids,
            binary_label_ids=b_ids,
            binary_group_id=row.get("binary_group_id", "").strip() or None,
            pixel_group_id=row.get("pixel_group_id", "").strip() or None,
            file_sha256_values=f_shas,
            pixel_sha256_values=p_shas,
            distinct_multiclass_label_count=int(row["distinct_multiclass_label_count"]),
            distinct_binary_label_count=int(row["distinct_binary_label_count"]),
            multiclass_consistent=_parse_bool(row["multiclass_consistent"]),
            binary_consistent=_parse_bool(row["binary_consistent"]),
            conflict_category=row["conflict_category"].strip(),
            affected_tasks=row["affected_tasks"].strip(),
            evaluation_risk=row["evaluation_risk"].strip(),
            verification_status=row["verification_status"].strip(),
        )
        unified_groups.append(ug)

    recomputed_audit_fp = compute_canonical_json_sha256({
        "dataset_version": str(audit_summary.get("dataset_version", "")),
        "manifest_fingerprint": manifest_val.computed_manifest_fingerprint,
        "config_fingerprint": str(audit_summary.get("config_fingerprint", "")),
        "unified_group_ids": [u.unified_group_id for u in unified_groups],
        "exact_pairs": int(audit_summary.get("exact_duplicate_pairs", -1)),
        "hypothetical_shared": int(audit_summary.get("hypothetical_cleaned_count_shared", -1)),
    })
    if summary_fp and recomputed_audit_fp != summary_fp:
        errors.append(
            "Recomputed Phase 4.4 audit fingerprint does not match stored audit_fingerprint: "
            f"expected {summary_fp}, recomputed {recomputed_audit_fp}"
        )

    if len(unified_groups) != int(audit_summary.get("unified_exact_duplicate_groups", -1)):
        errors.append(
            f"unified_duplicate_groups.csv count ({len(unified_groups)}) != "
            f"summary ({audit_summary.get('unified_exact_duplicate_groups')})."
        )
    if len(pairs_rows) != int(audit_summary.get("exact_duplicate_pairs", -1)):
        errors.append(
            f"duplicate_pairs.csv count ({len(pairs_rows)}) != "
            f"summary ({audit_summary.get('exact_duplicate_pairs')})."
        )

    # Validate verification evidence on candidate checks
    verification_evidence_by_group: Dict[str, str] = {}
    failed_checks: List[str] = []
    for vrow in verification_rows:
        passed = _parse_bool(vrow.get("passed", "false"))
        cgid = vrow.get("candidate_group_id", "").strip()
        ctype = vrow.get("candidate_type", "").strip()
        if not passed:
            failed_checks.append(f"{ctype}:{cgid}:{vrow.get('failure_reason', '')}")
        verification_evidence_by_group[cgid] = (
            f"{ctype}:{cgid} byte_equal={vrow.get('byte_equal')} "
            f"pixel_array_equal={vrow.get('pixel_array_equal')} "
            f"shape_equal={vrow.get('shape_equal')} passed={passed}"
        )
    if failed_checks:
        errors.append(f"Phase 4.4 duplicate verification contains failed checks: {failed_checks}")

    # Validate member consistency across unified_groups, duplicate_group_members.csv, and manifest
    seen_member_ids: Set[str] = set()
    members_by_group_csv: Dict[str, Set[str]] = {}
    for mrow in members_rows:
        sid = mrow["sample_id"].strip()
        ugid = mrow["unified_group_id"].strip()
        if sid in seen_member_ids:
            errors.append(f"Duplicate sample_id '{sid}' appears multiple times in duplicate_group_members.csv.")
        seen_member_ids.add(sid)
        members_by_group_csv.setdefault(ugid, set()).add(sid)

        sample = samples_by_id.get(sid)
        if sample is None:
            errors.append(f"Audit member sample_id '{sid}' not found in original manifest.")
            continue
        if sample.original_image_id != mrow["original_image_id"].strip():
            errors.append(f"Sample '{sid}' original_image_id mismatch between audit and manifest.")
        if sample.original_class_name != mrow["original_class_name"].strip():
            errors.append(f"Sample '{sid}' class mismatch between audit and manifest.")
        if sample.file_sha256 != mrow["file_sha256"].strip() or sample.pixel_sha256 != mrow["pixel_sha256"].strip():
            errors.append(f"Sample '{sid}' SHA-256 mismatch between audit and manifest.")

    if len(seen_member_ids) != int(audit_summary.get("images_involved_in_duplicates", -1)):
        errors.append(
            f"Unique duplicate members ({len(seen_member_ids)}) != summary images_involved_in_duplicates "
            f"({audit_summary.get('images_involved_in_duplicates')})."
        )

    cat_a_count = 0
    cat_b_count = 0
    cat_c_count = 0
    for ug in unified_groups:
        if not ug.verification_status.startswith("VERIFIED"):
            errors.append(f"Group '{ug.unified_group_id}' verification_status '{ug.verification_status}' is not VERIFIED.")
        if ug.member_count < 2 or len(ug.sample_ids) != ug.member_count:
            errors.append(f"Group '{ug.unified_group_id}' has invalid member_count={ug.member_count}.")
        if members_by_group_csv.get(ug.unified_group_id, set()) != set(ug.sample_ids):
            errors.append(f"Group '{ug.unified_group_id}' member IDs mismatch duplicate_group_members.csv.")

        for sid in ug.sample_ids:
            if sid not in samples_by_id:
                errors.append(f"Group '{ug.unified_group_id}' references unknown sample_id '{sid}'.")

        if ug.conflict_category == "Category_A_Same_Class":
            cat_a_count += 1
        elif ug.conflict_category == "Category_B_Cross_Class_Same_Binary":
            cat_b_count += 1
        elif ug.conflict_category == "Category_C_Cross_Class_Cross_Binary":
            cat_c_count += 1
        else:
            errors.append(f"Group '{ug.unified_group_id}' has unsupported conflict_category '{ug.conflict_category}'.")

    if cat_a_count != len(same_class_rows):
        errors.append(f"Category A count ({cat_a_count}) != same_class_duplicate_groups.csv ({len(same_class_rows)}).")
    if (cat_b_count + cat_c_count) != len(multiclass_conflict_rows):
        errors.append(
            f"Multiclass conflict count (Cat B + Cat C = {cat_b_count + cat_c_count}) != "
            f"multiclass_label_conflicts.csv ({len(multiclass_conflict_rows)})."
        )
    if cat_c_count != len(binary_conflict_rows):
        errors.append(f"Category C count ({cat_c_count}) != binary_label_conflicts.csv ({len(binary_conflict_rows)}).")

    return LoadedExactAuditBundle(
        manifest_validation=manifest_val,
        samples=bundle.samples,
        samples_by_id=samples_by_id,
        audit_summary=audit_summary,
        audit_fingerprint=summary_fp,
        unified_groups=unified_groups,
        group_members_rows=members_rows,
        duplicate_pairs_rows=pairs_rows,
        same_class_rows=same_class_rows,
        multiclass_conflict_rows=multiclass_conflict_rows,
        binary_conflict_rows=binary_conflict_rows,
        verification_rows=verification_rows,
        verification_evidence_by_group=verification_evidence_by_group,
        errors=errors,
        warnings=warnings,
    )
