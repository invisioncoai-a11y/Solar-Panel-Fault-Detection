"""Label consistency, conflict classification, and per-class/matrix distributions."""

from collections import Counter
from typing import Dict, List, Tuple

from Contracts.dataset_contracts import (
    BinaryDuplicateGroup,
    DatasetSampleRecord,
    DuplicateDistributionSummary,
    DuplicateLabelConflict,
    PixelDuplicateGroup,
    UnifiedExactDuplicateGroup,
)
from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING


def analyze_labels_and_distributions(
    samples: List[DatasetSampleRecord],
    binary_groups: List[BinaryDuplicateGroup],
    pixel_groups: List[PixelDuplicateGroup],
    unified_groups: List[UnifiedExactDuplicateGroup],
    duplicate_pairs: List[Tuple[str, DatasetSampleRecord, DatasetSampleRecord]],
    unique_file_hashes: int,
    unique_pixel_hashes: int,
) -> Tuple[List[DuplicateLabelConflict], List[DuplicateLabelConflict], DuplicateDistributionSummary]:
    """Classify label conflicts (Categories A/B/C) and compute class-conflict matrix."""
    multiclass_conflicts: List[DuplicateLabelConflict] = []
    binary_conflicts: List[DuplicateLabelConflict] = []

    for ug in unified_groups:
        if not ug.multiclass_consistent:
            conflict = DuplicateLabelConflict(
                unified_group_id=ug.unified_group_id,
                conflict_category=ug.conflict_category,
                member_count=ug.member_count,
                pair_count=ug.pair_count,
                original_image_ids=ug.original_image_ids,
                sample_ids=ug.sample_ids,
                original_class_labels=ug.original_class_labels,
                multiclass_label_ids=ug.multiclass_label_ids,
                binary_label_ids=ug.binary_label_ids,
                affected_tasks=ug.affected_tasks,
                description=(
                    f"Group {ug.unified_group_id} contains {ug.member_count} exact-identical images "
                    f"with conflicting classes {ug.original_class_labels}."
                ),
            )
            multiclass_conflicts.append(conflict)
            if not ug.binary_consistent:
                binary_conflicts.append(conflict)

    class_names = list(IMMUTABLE_CLASS_MAPPING.keys())
    total_per_class = Counter(s.original_class_name for s in samples)
    dup_per_class: Counter = Counter()
    groups_per_class: Dict[str, set] = {c: set() for c in class_names}
    normal_dup_records = 0
    anomaly_dup_records = 0

    for ug in unified_groups:
        for sid, cname, blabel in zip(ug.sample_ids, ug.original_class_labels, ug.binary_label_ids):
            dup_per_class[cname] += 1
            groups_per_class.setdefault(cname, set()).add(ug.unified_group_id)
            if blabel == 0:
                normal_dup_records += 1
            else:
                anomaly_dup_records += 1

    per_class_rows: List[Dict[str, object]] = []
    affected_classes_cnt = 0
    for cname in class_names:
        tot = total_per_class.get(cname, 0)
        dcnt = dup_per_class.get(cname, 0)
        if dcnt > 0:
            affected_classes_cnt += 1
        prop = round((dcnt / float(tot)) * 100.0, 4) if tot > 0 else 0.0
        per_class_rows.append({
            "class_id": IMMUTABLE_CLASS_MAPPING[cname],
            "original_class_name": cname,
            "total_class_samples": tot,
            "duplicate_records_involved": dcnt,
            "duplicate_groups_involved": len(groups_per_class.get(cname, set())),
            "duplicate_percentage_of_class": prop,
        })

    # Symmetric 12x12 class-to-class pair count matrix
    pair_matrix: Dict[str, Dict[str, int]] = {
        c1: {c2: 0 for c2 in class_names} for c1 in class_names
    }
    for _, s1, s2 in duplicate_pairs:
        c1, c2 = s1.original_class_name, s2.original_class_name
        pair_matrix[c1][c2] += 1
        if c1 != c2:
            pair_matrix[c2][c1] += 1

    matrix_rows: List[Dict[str, object]] = []
    for c1 in class_names:
        row: Dict[str, object] = {"class_name": c1}
        for c2 in class_names:
            row[c2] = pair_matrix[c1][c2]
        matrix_rows.append(row)

    size_hist = Counter(str(ug.member_count) for ug in unified_groups)
    images_involved = sum(ug.member_count for ug in unified_groups)
    total_pairs = sum(ug.pair_count for ug in unified_groups)
    total_excess = sum(ug.excess_copy_count for ug in unified_groups)

    same_cls_cnt = sum(1 for ug in unified_groups if ug.conflict_category == "Category_A_Same_Class")
    cat_b_cnt = sum(1 for ug in unified_groups if ug.conflict_category == "Category_B_Cross_Class_Same_Binary")
    cat_c_cnt = sum(1 for ug in unified_groups if ug.conflict_category == "Category_C_Cross_Class_Cross_Binary")

    summary = DuplicateDistributionSummary(
        total_samples=len(samples),
        unique_file_hashes=unique_file_hashes,
        unique_pixel_hashes=unique_pixel_hashes,
        binary_duplicate_group_count=len(binary_groups),
        pixel_duplicate_group_count=len(pixel_groups),
        unified_exact_duplicate_group_count=len(unified_groups),
        images_involved_in_duplicates=images_involved,
        exact_duplicate_pairs_count=total_pairs,
        excess_duplicate_copies_count=total_excess,
        hypothetical_unique_after_dedup=len(samples) - total_excess,
        same_class_group_count=same_cls_cnt,
        cross_class_same_binary_group_count=cat_b_cnt,
        cross_class_cross_binary_group_count=cat_c_cnt,
        cross_class_total_group_count=cat_b_cnt + cat_c_cnt,
        affected_classes_count=affected_classes_cnt,
        group_size_distribution=dict(sorted(size_hist.items(), key=lambda kv: int(kv[0]))),
        largest_group_size=max((ug.member_count for ug in unified_groups), default=0),
        normal_duplicate_records=normal_dup_records,
        anomaly_duplicate_records=anomaly_dup_records,
        per_class_distribution=per_class_rows,
        conflict_matrix=matrix_rows,
    )
    return multiclass_conflicts, binary_conflicts, summary
