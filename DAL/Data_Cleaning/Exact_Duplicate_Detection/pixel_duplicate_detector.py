"""Hash-based O(N) exact decoded pixel duplicate detection using shape, dtype, and pixel_sha256."""

from collections import defaultdict
from typing import Dict, List, Tuple

from Contracts.dataset_contracts import DatasetSampleRecord, PixelDuplicateGroup


def _id_sort_key(sample: DatasetSampleRecord) -> Tuple[int, int, str]:
    oid = sample.original_image_id
    return (0, int(oid), sample.sample_id) if oid.isdigit() else (1, 0, sample.sample_id)


def detect_pixel_duplicate_candidates(
    samples: List[DatasetSampleRecord],
) -> Tuple[List[PixelDuplicateGroup], Dict[str, List[DatasetSampleRecord]], int]:
    """Group samples in O(N) by canonical (width, height, channels, dtype, pixel_sha256)."""
    buckets: Dict[Tuple[int, int, int, str, str], List[DatasetSampleRecord]] = defaultdict(list)
    unique_raw_pixel_hashes = set()
    for sample in samples:
        if sample.pixel_sha256:
            unique_raw_pixel_hashes.add(sample.pixel_sha256)
            key = (sample.width, sample.height, sample.channels, sample.dtype, sample.pixel_sha256)
            buckets[key].append(sample)

    candidate_tuples: List[
        Tuple[Tuple[int, int, str], Tuple[int, int, int, str, str], List[DatasetSampleRecord]]
    ] = []
    for key, members in buckets.items():
        if len(members) >= 2:
            ordered = sorted(members, key=_id_sort_key)
            candidate_tuples.append((_id_sort_key(ordered[0]), key, ordered))

    candidate_tuples.sort(key=lambda item: (item[0], item[1][4]))

    groups: List[PixelDuplicateGroup] = []
    members_by_gid: Dict[str, List[DatasetSampleRecord]] = {}
    used_gids: Dict[str, int] = {}

    for _, (w, h, ch, dt, pix_sha), ordered in candidate_tuples:
        base_gid = f"PIX_{pix_sha[:12]}"
        occ = used_gids.get(base_gid, 0) + 1
        used_gids[base_gid] = occ
        gid = base_gid if occ == 1 else f"{base_gid}_{w}x{h}_{occ}"

        file_hashes = [m.file_sha256 for m in ordered]
        groups.append(
            PixelDuplicateGroup(
                group_id=gid,
                pixel_sha256=pix_sha,
                member_count=len(ordered),
                sample_ids=[m.sample_id for m in ordered],
                original_class_labels=[m.original_class_name for m in ordered],
                file_sha256_values=file_hashes,
                width=w,
                height=h,
                channels=ch,
                dtype=dt,
                binary_hashes_match=(len(set(file_hashes)) == 1),
                verification_status="PENDING",
            )
        )
        members_by_gid[gid] = ordered

    return groups, members_by_gid, len(unique_raw_pixel_hashes)
