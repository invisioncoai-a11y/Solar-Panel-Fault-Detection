"""Unified exact duplicate cluster builder avoiding binary/pixel double-counting."""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from Contracts.dataset_contracts import (
    BinaryDuplicateGroup,
    DatasetSampleRecord,
    ExactMatchVerificationResult,
    PixelDuplicateGroup,
    UnifiedExactDuplicateGroup,
)
from Utilities.hashing import compute_canonical_json_sha256


def _sample_sort_key(sample: DatasetSampleRecord) -> Tuple[int, int, str]:
    oid = sample.original_image_id
    return (0, int(oid), sample.sample_id) if oid.isdigit() else (1, 0, sample.sample_id)


def build_unified_duplicate_groups(
    samples_by_id: Dict[str, DatasetSampleRecord],
    binary_groups: List[BinaryDuplicateGroup],
    pixel_groups: List[PixelDuplicateGroup],
    verification_by_gid: Dict[str, ExactMatchVerificationResult],
) -> Tuple[List[UnifiedExactDuplicateGroup], List[Tuple[str, DatasetSampleRecord, DatasetSampleRecord]]]:
    """Merge verified binary & pixel duplicate groups cleanly via connected components."""
    parent: Dict[str, str] = {}
    sid_to_bin_gid: Dict[str, str] = {}
    sid_to_pix_gid: Dict[str, str] = {}

    def _find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for bg in binary_groups:
        sids = bg.sample_ids
        for sid in sids:
            sid_to_bin_gid[sid] = bg.group_id
            _union(sids[0], sid)

    for pg in pixel_groups:
        sids = pg.sample_ids
        for sid in sids:
            sid_to_pix_gid[sid] = pg.group_id
            _union(sids[0], sid)

    components: Dict[str, List[DatasetSampleRecord]] = defaultdict(list)
    for sid in parent.keys():
        components[_find(sid)].append(samples_by_id[sid])

    ordered_components: List[Tuple[Tuple[int, int, str], List[DatasetSampleRecord]]] = []
    for members in components.values():
        ordered = sorted(members, key=_sample_sort_key)
        ordered_components.append((_sample_sort_key(ordered[0]), ordered))
    ordered_components.sort(key=lambda item: item[0])

    unified_groups: List[UnifiedExactDuplicateGroup] = []
    all_pairs: List[Tuple[str, DatasetSampleRecord, DatasetSampleRecord]] = []

    for _, ordered in ordered_components:
        n = len(ordered)
        pair_cnt = (n * (n - 1)) // 2
        excess_cnt = n - 1
        sids = [m.sample_id for m in ordered]

        bin_gids = sorted({sid_to_bin_gid[s] for s in sids if s in sid_to_bin_gid})
        pix_gids = sorted({sid_to_pix_gid[s] for s in sids if s in sid_to_pix_gid})
        bin_gid: Optional[str] = bin_gids[0] if len(bin_gids) == 1 else (";".join(bin_gids) if bin_gids else None)
        pix_gid: Optional[str] = pix_gids[0] if len(pix_gids) == 1 else (";".join(pix_gids) if pix_gids else None)

        bin_ok = all(verification_by_gid[g].passed for g in bin_gids if g in verification_by_gid) if bin_gids else False
        pix_ok = all(verification_by_gid[g].passed for g in pix_gids if g in verification_by_gid) if pix_gids else False

        any_fail = any(
            (not verification_by_gid[g].passed)
            for g in (bin_gids + pix_gids)
            if g in verification_by_gid
        )

        if any_fail:
            rel_type = "verification_failed"
            ver_status = "FAILED"
        elif bin_gids and pix_gids and len({m.file_sha256 for m in ordered}) == 1 and len({m.pixel_sha256 for m in ordered}) == 1:
            rel_type = "binary_and_pixel_identical"
            ver_status = "VERIFIED" if (bin_ok and pix_ok) else "HASH_ONLY"
        elif pix_gids and len({m.pixel_sha256 for m in ordered}) == 1:
            rel_type = "pixel_identical_binary_different"
            ver_status = "VERIFIED" if pix_ok else "HASH_ONLY"
        else:
            rel_type = "binary_identical_pixel_verified"
            ver_status = "VERIFIED" if bin_ok else "HASH_ONLY"

        mc_labels = [m.multiclass_label_id for m in ordered]
        bin_labels = [m.binary_label_id for m in ordered]
        distinct_mc = len(set(mc_labels))
        distinct_bin = len(set(bin_labels))
        mc_consistent = distinct_mc == 1
        bin_consistent = distinct_bin == 1

        if mc_consistent:
            conflict_cat = "Category_A_Same_Class"
            affected = "None (redundancy only)"
            risk = "Duplicate samples may straddle splits causing optimistic evaluation bias if ungrouped."
        elif bin_consistent:
            conflict_cat = "Category_B_Cross_Class_Same_Binary"
            affected = "Multiclass (12-class) only"
            risk = "Contradictory 12-class labels on identical pixels; consistent Binary (Normal/Anomaly) label."
        else:
            conflict_cat = "Category_C_Cross_Class_Cross_Binary"
            affected = "Both Multiclass (12-class) and Binary (2-class)"
            risk = "Contradictory ground-truth labels across both Anomaly vs No-Anomaly and fault subtypes."

        fp = compute_canonical_json_sha256({"sample_ids": sids, "rel": rel_type})
        ugid = f"EDG_{fp[:12]}"

        unified_groups.append(
            UnifiedExactDuplicateGroup(
                unified_group_id=ugid,
                relationship_type=rel_type,
                member_count=n,
                pair_count=pair_cnt,
                excess_copy_count=excess_cnt,
                sample_ids=sids,
                original_image_ids=[m.original_image_id for m in ordered],
                relative_image_paths=[m.relative_image_path for m in ordered],
                original_class_labels=[m.original_class_name for m in ordered],
                multiclass_label_ids=mc_labels,
                binary_label_ids=bin_labels,
                binary_group_id=bin_gid,
                pixel_group_id=pix_gid,
                file_sha256_values=[m.file_sha256 for m in ordered],
                pixel_sha256_values=[m.pixel_sha256 for m in ordered],
                distinct_multiclass_label_count=distinct_mc,
                distinct_binary_label_count=distinct_bin,
                multiclass_consistent=mc_consistent,
                binary_consistent=bin_consistent,
                conflict_category=conflict_cat,
                affected_tasks=affected,
                evaluation_risk=risk,
                verification_status=ver_status,
            )
        )

        for i in range(n):
            for j in range(i + 1, n):
                all_pairs.append((ugid, ordered[i], ordered[j]))

    return unified_groups, all_pairs
