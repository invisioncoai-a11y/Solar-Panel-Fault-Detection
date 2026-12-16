"""Read-only validator and loader verifying Phases 4.1, 4.2, 4.4, and 4.5 before Phase 4.6."""

import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetInspectionConfig,
    DatasetSampleRecord,
    ManifestValidationResult,
    NearDuplicateDetectionConfig,
)
from DAL.Dataset_Inspection_and_Validation.manifest_validator import (
    validate_and_load_manifest,
)
from Utilities.hashing import compute_canonical_json_sha256

_REQUIRED_EXACT_AUDIT_FILES = (
    "exact_duplicate_summary.json",
    "unified_duplicate_groups.csv",
    "audit_fingerprint.sha256",
)

_REQUIRED_DECISION_FILES = (
    "duplicate_resolution_summary.json",
    "cleaning_policy_config_snapshot.json",
    "sample_retention_decisions.csv",
    "eligible_samples_manifest.csv",
    "excluded_samples_manifest.csv",
    "ambiguous_annotations_quarantine.csv",
    "cleaning_policy_validation.json",
    "policy_fingerprint.sha256",
)


@dataclass(frozen=True)
class LoadedResolutionBundle:
    """Validated Phase 4.2 manifest, Phase 4.4 audit, and Phase 4.5 retention populations."""

    manifest_validation: ManifestValidationResult
    samples: List[DatasetSampleRecord]
    samples_by_id: Dict[str, DatasetSampleRecord]
    eligible_sample_ids: List[str]
    eligible_sample_set: Set[str]
    excluded_sample_ids: List[str]
    excluded_sample_set: Set[str]
    eligibility_by_sample_id: Dict[str, str]
    reason_by_sample_id: Dict[str, str]
    exact_duplicate_pair_keys: Set[Tuple[str, str]]
    exact_duplicate_groups_count: int
    manifest_fingerprint: str
    exact_audit_fingerprint: str
    cleaning_policy_fingerprint: str
    resolution_summary: Dict[str, Any]
    errors: List[str]
    warnings: List[str]

    @property
    def valid(self) -> bool:
        return not self.errors and self.manifest_validation.valid


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _failed_bundle(
    manifest_val: ManifestValidationResult,
    errors: List[str],
    warnings: List[str],
) -> LoadedResolutionBundle:
    return LoadedResolutionBundle(
        manifest_validation=manifest_val,
        samples=[],
        samples_by_id={},
        eligible_sample_ids=[],
        eligible_sample_set=set(),
        excluded_sample_ids=[],
        excluded_sample_set=set(),
        eligibility_by_sample_id={},
        reason_by_sample_id={},
        exact_duplicate_pair_keys=set(),
        exact_duplicate_groups_count=0,
        manifest_fingerprint="",
        exact_audit_fingerprint="",
        cleaning_policy_fingerprint="",
        resolution_summary={},
        errors=errors,
        warnings=warnings,
    )


def validate_and_load_resolution_state(
    acq_config: DatasetAcquisitionConfig,
    insp_config: DatasetInspectionConfig,
    near_config: NearDuplicateDetectionConfig,
    acq_result: DatasetAcquisitionResult,
) -> LoadedResolutionBundle:
    """Verify upstream Phase 4.1-4.5 integrity, fingerprints, and exact-cleaning populations."""
    errors: List[str] = []
    warnings: List[str] = list(acq_result.warnings)

    empty_manifest = ManifestValidationResult(
        near_config.input_manifest_dir, False, "", "", "", 0, False, False, False, False,
        False, False, False, "", "", False, False, False, False, [], [],
    )
    if acq_result.dataset_availability_status != "AVAILABLE_AND_VERIFIED":
        errors.extend(acq_result.errors or ["Phase 4.1 acquisition prerequisite is not verified."])
        return _failed_bundle(empty_manifest, errors, warnings)

    if near_config.strict_integrity_verification:
        if acq_result.checksum_verification_status != "VERIFIED":
            errors.append(
                f"Archive checksum verification is '{acq_result.checksum_verification_status}' (expected 'VERIFIED')."
            )
        if not acq_result.read_only_status:
            errors.append("Acquisition read_only_status must be True.")

    # Phase 4.2 manifest validation
    manifest_insp_cfg = replace(insp_config, manifest_dir=near_config.input_manifest_dir)
    man_bundle = validate_and_load_manifest(acq_config=acq_config, insp_config=manifest_insp_cfg)
    manifest_val = man_bundle.validation
    warnings.extend(manifest_val.warnings)
    if not manifest_val.valid:
        errors.extend(manifest_val.errors)
        return _failed_bundle(manifest_val, errors, warnings)

    man_fp = manifest_val.computed_manifest_fingerprint
    if near_config.expected_manifest_fingerprint and man_fp != near_config.expected_manifest_fingerprint:
        errors.append(
            f"Manifest fingerprint mismatch: expected {near_config.expected_manifest_fingerprint}, got {man_fp}."
        )

    # Phase 4.4 exact duplicate audit verification
    exact_dir = Path(near_config.input_exact_audit_dir).resolve()
    missing_exact = [f for f in _REQUIRED_EXACT_AUDIT_FILES if not (exact_dir / f).is_file()]
    if missing_exact:
        errors.append(f"Missing required Phase 4.4 audit files: {missing_exact}")
        return _failed_bundle(manifest_val, errors, warnings)

    with (exact_dir / "exact_duplicate_summary.json").open("r", encoding="utf-8") as handle:
        exact_summary = json.load(handle)
    exact_fp_file = (exact_dir / "audit_fingerprint.sha256").read_text(encoding="utf-8").strip().split()[0].lower()
    exact_fp = str(exact_summary.get("audit_fingerprint", "")).strip().lower()
    if not exact_fp or exact_fp != exact_fp_file:
        errors.append("Phase 4.4 audit_fingerprint.sha256 disagrees with exact_duplicate_summary.json.")
    if near_config.expected_duplicate_audit_fingerprint and exact_fp != near_config.expected_duplicate_audit_fingerprint:
        errors.append(
            f"Phase 4.4 audit fingerprint mismatch: expected {near_config.expected_duplicate_audit_fingerprint}, "
            f"got {exact_fp}."
        )
    if str(exact_summary.get("manifest_fingerprint", "")) != man_fp:
        errors.append("Phase 4.4 summary manifest_fingerprint does not match Phase 4.2 manifest.")

    exact_pair_keys: Set[Tuple[str, str]] = set()
    unified_rows = _read_csv_rows(exact_dir / "unified_duplicate_groups.csv")
    for urow in unified_rows:
        sids = sorted(s.strip() for s in urow["sample_ids"].split(";") if s.strip())
        for i in range(len(sids)):
            for j in range(i + 1, len(sids)):
                exact_pair_keys.add((sids[i], sids[j]))

    # Phase 4.5 cleaning decision verification
    dec_dir = Path(near_config.input_cleaning_decision_dir).resolve()
    missing_dec = [f for f in _REQUIRED_DECISION_FILES if not (dec_dir / f).is_file()]
    if missing_dec:
        errors.append(f"Missing required Phase 4.5 decision files: {missing_dec}")
        return _failed_bundle(manifest_val, errors, warnings)

    with (dec_dir / "duplicate_resolution_summary.json").open("r", encoding="utf-8") as handle:
        res_summary = json.load(handle)
    with (dec_dir / "cleaning_policy_validation.json").open("r", encoding="utf-8") as handle:
        pol_val_json = json.load(handle)

    pol_fp_file = (dec_dir / "policy_fingerprint.sha256").read_text(encoding="utf-8").strip().split()[0].lower()
    pol_fp = str(res_summary.get("policy_fingerprint", "")).strip().lower()
    if not pol_fp or pol_fp != pol_fp_file:
        errors.append("Phase 4.5 policy_fingerprint.sha256 disagrees with duplicate_resolution_summary.json.")
    if near_config.expected_cleaning_policy_fingerprint and pol_fp != near_config.expected_cleaning_policy_fingerprint:
        errors.append(
            f"Phase 4.5 cleaning policy fingerprint mismatch: expected {near_config.expected_cleaning_policy_fingerprint}, "
            f"got {pol_fp}."
        )
    if str(res_summary.get("original_manifest_fingerprint", "")) != man_fp:
        errors.append("Phase 4.5 summary original_manifest_fingerprint does not match Phase 4.2 manifest.")
    if str(res_summary.get("duplicate_audit_fingerprint", "")) != exact_fp:
        errors.append("Phase 4.5 summary duplicate_audit_fingerprint does not match Phase 4.4 audit.")
    if not bool(pol_val_json.get("passed", False)) or int(pol_val_json.get("remaining_exact_duplicates_in_eligible", -1)) != 0:
        errors.append("Phase 4.5 cleaning_policy_validation.json did not pass with 0 remaining exact duplicates.")

    all_dec_rows = _read_csv_rows(dec_dir / "sample_retention_decisions.csv")
    elig_rows = _read_csv_rows(dec_dir / "eligible_samples_manifest.csv")
    excl_rows = _read_csv_rows(dec_dir / "excluded_samples_manifest.csv")
    ambig_rows = _read_csv_rows(dec_dir / "ambiguous_annotations_quarantine.csv")

    samples_ordered = sorted(man_bundle.samples, key=lambda s: (int(s.original_image_id), s.sample_id))
    samples_by_id = {s.sample_id: s for s in samples_ordered}

    if len(all_dec_rows) != len(samples_ordered):
        errors.append(
            f"Phase 4.5 retention decisions count ({len(all_dec_rows)}) != original manifest count ({len(samples_ordered)})."
        )

    eligibility_by_sid: Dict[str, str] = {}
    reason_by_sid: Dict[str, str] = {}
    for row in all_dec_rows:
        sid = row["original_sample_id"].strip()
        src = samples_by_id.get(sid)
        if src is None:
            errors.append(f"Phase 4.5 decision references unknown sample_id '{sid}'.")
            continue
        if (
            row["original_image_id"].strip() != src.original_image_id
            or row["original_filepath"].strip() != src.relative_image_path
            or row["original_class_name"].strip() != src.original_class_name
            or int(row["original_multiclass_label_id"]) != src.multiclass_label_id
            or int(row["original_binary_label_id"]) != src.binary_label_id
        ):
            errors.append(f"Phase 4.5 decision drifted from original label/filepath for '{sid}'.")
        dec = row["eligibility_decision"].strip()
        if dec not in {"RETAIN", "EXCLUDE"}:
            errors.append(f"Invalid eligibility_decision '{dec}' for '{sid}'.")
        eligibility_by_sid[sid] = dec
        reason_by_sid[sid] = row["reason_code"].strip()

    eligible_ids = [r["original_sample_id"].strip() for r in elig_rows]
    excluded_ids = [r["original_sample_id"].strip() for r in excl_rows]
    eligible_set = set(eligible_ids)
    excluded_set = set(excluded_ids)

    if len(eligible_ids) != len(eligible_set) or len(excluded_ids) != len(excluded_set):
        errors.append("Duplicate sample_ids detected in eligible or excluded manifests.")
    if eligible_set & excluded_set:
        errors.append("Eligible and excluded Phase 4.5 manifests are not disjoint.")
    if (eligible_set | excluded_set) != set(samples_by_id.keys()):
        errors.append("Union of Phase 4.5 eligible + excluded manifests does not cover all original samples.")
    if len(eligible_ids) != int(res_summary.get("total_eligible_retained", -1)):
        errors.append("Eligible manifest row count disagrees with Phase 4.5 summary total_eligible_retained.")
    if len(excluded_ids) != int(res_summary.get("total_excluded", -1)):
        errors.append("Excluded manifest row count disagrees with Phase 4.5 summary total_excluded.")

    # Verify zero exact duplicates inside eligible set independently via (file_sha256, pixel_sha256)
    seen_fhash: Set[str] = set()
    seen_phash: Set[Tuple[int, int, int, str, str]] = set()
    for sid in eligible_ids:
        s = samples_by_id.get(sid)
        if s is None:
            continue
        if s.file_sha256 in seen_fhash:
            errors.append(f"Exact file_sha256 collision inside eligible set for '{sid}'.")
        seen_fhash.add(s.file_sha256)
        pkey = (s.width, s.height, s.channels, s.dtype, s.pixel_sha256)
        if pkey in seen_phash:
            errors.append(f"Exact pixel_sha256 collision inside eligible set for '{sid}'.")
        seen_phash.add(pkey)

    recomputed_pol_fp = compute_canonical_json_sha256({
        "dataset_version": str(res_summary.get("dataset_version", "")),
        "policy_version": str(res_summary.get("policy_version", "")),
        "original_manifest_fingerprint": man_fp,
        "duplicate_audit_fingerprint": exact_fp,
        "config_fingerprint": str(res_summary.get("config_fingerprint", "")),
        "retained_sample_ids": eligible_ids,
        "excluded_sample_ids_and_reasons": [
            [r["original_sample_id"].strip(), r["reason_code"].strip()] for r in excl_rows
        ],
        "ambiguous_sample_ids": [r["original_sample_id"].strip() for r in ambig_rows],
    })
    if pol_fp and recomputed_pol_fp != pol_fp:
        errors.append(
            f"Recomputed Phase 4.5 policy_fingerprint ({recomputed_pol_fp}) != stored ({pol_fp})."
        )

    return LoadedResolutionBundle(
        manifest_validation=manifest_val,
        samples=samples_ordered,
        samples_by_id=samples_by_id,
        eligible_sample_ids=eligible_ids,
        eligible_sample_set=eligible_set,
        excluded_sample_ids=excluded_ids,
        excluded_sample_set=excluded_set,
        eligibility_by_sample_id=eligibility_by_sid,
        reason_by_sample_id=reason_by_sid,
        exact_duplicate_pair_keys=exact_pair_keys,
        exact_duplicate_groups_count=len(unified_rows),
        manifest_fingerprint=man_fp,
        exact_audit_fingerprint=exact_fp,
        cleaning_policy_fingerprint=pol_fp,
        resolution_summary=res_summary,
        errors=errors,
        warnings=warnings,
    )
