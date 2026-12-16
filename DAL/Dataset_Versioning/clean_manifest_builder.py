"""Manifest builder constructing canonical CleanSampleRecord rows and class comparisons."""

from typing import Dict, List, Tuple

from Contracts.dataset_contracts import (
    CleanSampleRecord,
    DatasetSampleRecord,
    DatasetVersioningConfig,
)
from DAL.Dataset_Loading.label_encoder import ID_TO_CLASS_NAME, IMMUTABLE_CLASS_MAPPING
from DAL.Dataset_Versioning.eligibility_resolver import ResolvedEligibilitySet
from DAL.Dataset_Versioning.similarity_group_integrator import IntegratedSimilarityGroups


def build_clean_manifest(
    samples_by_id: Dict[str, DatasetSampleRecord],
    eligibility: ResolvedEligibilitySet,
    groups: IntegratedSimilarityGroups,
    ver_config: DatasetVersioningConfig,
    manifest_fingerprint: str,
    cleaning_policy_fingerprint: str,
    grouping_fingerprint: str,
) -> Tuple[List[CleanSampleRecord], Dict[str, int], Dict[str, int], List[Dict[str, object]]]:
    """Construct immutable clean_19972 records referencing original native images logically."""
    clean_records: List[CleanSampleRecord] = []
    clean_cls_counts: Dict[str, int] = {c: 0 for c in IMMUTABLE_CLASS_MAPPING}
    orig_cls_counts: Dict[str, int] = {c: 0 for c in IMMUTABLE_CLASS_MAPPING}
    excl_cls_counts: Dict[str, int] = {c: 0 for c in IMMUTABLE_CLASS_MAPPING}

    for src in samples_by_id.values():
        orig_cls_counts[src.original_class_name] += 1
        if src.sample_id in eligibility.excluded_set:
            excl_cls_counts[src.original_class_name] += 1

    clean_bin_counts = {"Normal": 0, "Anomaly": 0}

    for sid in eligibility.retained_sample_ids:
        src = samples_by_id[sid]
        ret_row = eligibility.retention_by_sid[sid]
        grp_row = groups.assignment_by_sid[sid]

        clean_cls_counts[src.original_class_name] += 1
        clean_bin_counts["Normal" if src.binary_label_id == 0 else "Anomaly"] += 1

        clean_records.append(
            CleanSampleRecord(
                original_sample_id=src.sample_id,
                original_image_id=src.original_image_id,
                original_filepath=src.relative_image_path,
                original_class_name=src.original_class_name,
                multiclass_label_id=src.multiclass_label_id,
                binary_label_id=src.binary_label_id,
                width=src.width,
                height=src.height,
                channels=src.channels,
                image_format=src.image_format,
                color_mode=src.color_mode,
                dtype=src.dtype,
                bit_depth=src.bit_depth,
                file_sha256=src.file_sha256,
                pixel_sha256=src.pixel_sha256,
                retention_decision=ret_row["eligibility_decision"].strip(),
                retention_reason_code=ret_row["reason_code"].strip(),
                exact_duplicate_group_id=ret_row.get("duplicate_group_id", "").strip(),
                similarity_group_id=grp_row["similarity_group_id"].strip(),
                similarity_group_size=int(grp_row["group_size"]),
                similarity_group_category=grp_row["group_category"].strip(),
                similarity_grouping_policy=ver_config.approved_grouping_policy_name,
                source_dataset_version=ver_config.source_dataset_version,
                source_manifest_fingerprint=manifest_fingerprint,
                source_cleaning_policy_fingerprint=cleaning_policy_fingerprint,
                source_grouping_fingerprint=grouping_fingerprint,
            )
        )

    comparison_rows: List[Dict[str, object]] = []
    for cid in sorted(ID_TO_CLASS_NAME.keys()):
        cname = ID_TO_CLASS_NAME[cid]
        o_n = orig_cls_counts[cname]
        e_n = excl_cls_counts[cname]
        c_n = clean_cls_counts[cname]
        comparison_rows.append({
            "class_id": cid,
            "original_class_name": cname,
            "original_count": o_n,
            "excluded_count": e_n,
            "clean_count": c_n,
            "retention_percentage": round((c_n / o_n * 100.0) if o_n else 0.0, 4),
            "original_share_percentage": round((o_n / len(samples_by_id) * 100.0) if samples_by_id else 0.0, 4),
            "clean_share_percentage": round((c_n / len(clean_records) * 100.0) if clean_records else 0.0, 4),
        })

    return clean_records, clean_cls_counts, clean_bin_counts, comparison_rows
