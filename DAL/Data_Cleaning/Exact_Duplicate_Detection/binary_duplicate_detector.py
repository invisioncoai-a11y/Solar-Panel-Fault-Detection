"""Hash-based O(N) exact binary duplicate detection using file_sha256."""

from collections import defaultdict
from typing import Dict, List, Tuple

from Contracts.dataset_contracts import BinaryDuplicateGroup, DatasetSampleRecord


def _id_sort_key(sample: DatasetSampleRecord) -> Tuple[int, int, str]:
    oid = sample.original_image_id
    return (0, int(oid), sample.sample_id) if oid.isdigit() else (1, 0, sample.sample_id)


def detect_binary_duplicate_candidates(
    samples: List[DatasetSampleRecord],
) -> Tuple[List[BinaryDuplicateGroup], Dict[str, List[DatasetSampleRecord]], int]:
    """Group samples in O(N) by file_sha256 without pairwise comparison."""
    buckets: Dict[str, List[DatasetSampleRecord]] = defaultdict(list)
    for sample in samples:
        if sample.file_sha256:
            buckets[sample.file_sha256].append(sample)

    unique_file_hashes = len(buckets)
    candidate_tuples: List[Tuple[Tuple[int, int, str], str, List[DatasetSampleRecord]]] = []
    for sha_val, members in buckets.items():
        if len(members) >= 2:
            ordered = sorted(members, key=_id_sort_key)
            candidate_tuples.append((_id_sort_key(ordered[0]), sha_val, ordered))

    candidate_tuples.sort(key=lambda item: (item[0], item[1]))

    groups: List[BinaryDuplicateGroup] = []
    members_by_gid: Dict[str, List[DatasetSampleRecord]] = {}
    for _, sha_val, ordered in candidate_tuples:
        gid = f"BIN_{sha_val[:12]}"
        mc_labels = [m.multiclass_label_id for m in ordered]
        bin_labels = [m.binary_label_id for m in ordered]
        distinct_mc = len(set(mc_labels))
        distinct_bin = len(set(bin_labels))
        if distinct_mc == 1:
            cls_tag = "same_class"
        elif distinct_bin == 1:
            cls_tag = "cross_class_same_binary"
        else:
            cls_tag = "cross_class_cross_binary"

        groups.append(
            BinaryDuplicateGroup(
                group_id=gid,
                file_sha256=sha_val,
                member_count=len(ordered),
                sample_ids=[m.sample_id for m in ordered],
                original_image_ids=[m.original_image_id for m in ordered],
                relative_image_paths=[m.relative_image_path for m in ordered],
                original_class_labels=[m.original_class_name for m in ordered],
                multiclass_label_ids=mc_labels,
                binary_label_ids=bin_labels,
                file_sizes=[m.file_size_bytes for m in ordered],
                distinct_multiclass_label_count=distinct_mc,
                distinct_binary_label_count=distinct_bin,
                duplicate_classification=cls_tag,
                verification_status="PENDING",
            )
        )
        members_by_gid[gid] = ordered

    return groups, members_by_gid, unique_file_hashes
