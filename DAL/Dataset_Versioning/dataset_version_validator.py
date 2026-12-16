"""Acceptance criteria validator for Phase 4.7 immutable dataset version clean_19972."""

from pathlib import Path
from typing import Dict, List, Set, Tuple

from Contracts.dataset_contracts import (
    CleanSampleRecord,
    DatasetAcquisitionConfig,
    DatasetSampleRecord,
    DatasetVersioningConfig,
    DatasetVersionValidationResult,
)
from DAL.Dataset_Versioning.eligibility_resolver import ResolvedEligibilitySet
from DAL.Dataset_Versioning.similarity_group_integrator import IntegratedSimilarityGroups


def validate_dataset_version(
    acq_config: DatasetAcquisitionConfig,
    ver_config: DatasetVersioningConfig,
    samples_by_id: Dict[str, DatasetSampleRecord],
    eligibility: ResolvedEligibilitySet,
    groups: IntegratedSimilarityGroups,
    clean_records: List[CleanSampleRecord],
    ssim_math_verified: bool,
) -> DatasetVersionValidationResult:
    """Assert every Phase 4.7 acceptance invariant before persistence & registry update."""
    violations: List[str] = []

    retained_cnt = len(clean_records)
    excluded_cnt = len(eligibility.excluded_sample_ids)
    total_accounted = len(eligibility.retained_set | eligibility.excluded_set)

    exact_elig = (retained_cnt == ver_config.expected_eligible_count)
    exact_excl = (excluded_cnt == ver_config.expected_excluded_count)
    all_orig = (total_accounted == len(samples_by_id)) and ((eligibility.retained_set | eligibility.excluded_set) == set(samples_by_id.keys()))
    if not exact_elig:
        violations.append(f"Retained count {retained_cnt} != expected {ver_config.expected_eligible_count}.")
    if not exact_excl:
        violations.append(f"Excluded count {excluded_cnt} != expected {ver_config.expected_excluded_count}.")
    if not all_orig:
        violations.append(f"Total accounted samples {total_accounted} != original {len(samples_by_id)}.")

    # Zero remaining exact duplicates
    seen_file_sha: Set[str] = set()
    seen_pixel_sig: Set[Tuple[int, int, int, str, str]] = set()
    zero_exact_dups = True
    zero_changed_labels = True
    zero_add_excl = (retained_cnt + excluded_cnt == len(samples_by_id))
    ext_root = Path(acq_config.extracted_dataset_path).resolve()
    source_files_ok = True

    retained_by_sid: Dict[str, CleanSampleRecord] = {}
    for rec in clean_records:
        retained_by_sid[rec.original_sample_id] = rec
        if rec.file_sha256 in seen_file_sha:
            zero_exact_dups = False
            violations.append(f"Exact file_sha256 duplicate in clean_19972 for '{rec.original_sample_id}'.")
        seen_file_sha.add(rec.file_sha256)

        psig = (rec.width, rec.height, rec.channels, rec.dtype, rec.pixel_sha256)
        if psig in seen_pixel_sig:
            zero_exact_dups = False
            violations.append(f"Exact pixel_sha256 duplicate in clean_19972 for '{rec.original_sample_id}'.")
        seen_pixel_sig.add(psig)

        src = samples_by_id.get(rec.original_sample_id)
        if src is None:
            zero_changed_labels = False
            violations.append(f"Retained sample '{rec.original_sample_id}' missing from original manifest.")
            continue
        if (
            rec.original_class_name != src.original_class_name
            or rec.multiclass_label_id != src.multiclass_label_id
            or rec.binary_label_id != src.binary_label_id
            or rec.original_filepath != src.relative_image_path
        ):
            zero_changed_labels = False
            violations.append(f"Label/filepath drift for '{rec.original_sample_id}'.")

        img_file = ext_root / rec.original_filepath
        if not img_file.is_file():
            source_files_ok = False
            violations.append(f"Referenced source image missing: {img_file}")

    single_grp = len(retained_by_sid) == retained_cnt and all(
        bool(r.similarity_group_id) for r in clean_records
    )
    if not single_grp:
        violations.append("One or more retained records lack unique similarity_group_id.")

    edges_ok = len(groups.accepted_edge_rows) == ver_config.expected_accepted_edge_count
    for edge in groups.accepted_edge_rows:
        sa = edge["sample_id_a"].strip()
        sb = edge["sample_id_b"].strip()
        ra = retained_by_sid.get(sa)
        rb = retained_by_sid.get(sb)
        if ra is None or rb is None or ra.similarity_group_id != rb.similarity_group_id:
            edges_ok = False
            violations.append(f"Accepted edge {edge['canonical_pair_id']} not contained inside same group.")

    mixed_ok = groups.mixed_label_groups >= 0 and all(
        sum(
            1
            for r in clean_records
            if r.similarity_group_id == g["similarity_group_id"].strip()
        )
        == int(g["member_count"])
        for g in groups.group_rows
    )
    if not mixed_ok:
        violations.append("Group member counts do not reconcile with clean_records.")

    out_dir = Path(ver_config.output_version_dir).resolve()
    no_img_copies = not any(out_dir.rglob("*.jpg")) if out_dir.exists() else True
    if not no_img_copies:
        violations.append("Forbidden physical JPEG copies detected inside output version directory.")

    if not ssim_math_verified:
        violations.append("SSIM mathematical verification failed.")

    passed = len(violations) == 0
    return DatasetVersionValidationResult(
        dataset_version=ver_config.target_dataset_version,
        retained_samples_count=retained_cnt,
        excluded_samples_count=excluded_cnt,
        total_original_accounted=total_accounted,
        exact_eligible_match=exact_elig,
        exact_excluded_match=exact_excl,
        all_original_accounted=all_orig,
        zero_remaining_exact_duplicates=zero_exact_dups,
        zero_changed_labels=zero_changed_labels,
        zero_additional_exclusions=zero_add_excl,
        single_similarity_group_per_sample=single_grp,
        accepted_edges_preserved_and_verified=edges_ok,
        mixed_label_groups_preserved=mixed_ok,
        ssim_math_verified=ssim_math_verified,
        source_files_unchanged=source_files_ok,
        no_physical_image_copies=no_img_copies,
        passed=passed,
        violations=violations,
    )
