"""Split assignment builder expanding group allocations into sample-level manifests."""

from typing import Dict, List, Tuple

from DAL.Data_Splitting.stratified_group_splitter import GroupSplitResult


def build_sample_split_manifests(
    clean_rows: List[Dict[str, str]],
    group_split: GroupSplitResult,
    split_version: str,
) -> Tuple[List[Dict[str, str]], Dict[str, List[Dict[str, str]]]]:
    """Build combined and per-partition manifests preserving original fields and group IDs."""
    combined_rows: List[Dict[str, str]] = []
    by_partition: Dict[str, List[Dict[str, str]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    ordered_clean = sorted(
        clean_rows,
        key=lambda r: (int(r["original_image_id"]), r["original_sample_id"]),
    )

    for row in ordered_clean:
        gid = row["similarity_group_id"].strip()
        part = group_split.partition_of_group[gid]
        enriched = {
            **row,
            "partition": part,
            "split_version": split_version,
        }
        combined_rows.append(enriched)
        by_partition[part].append(enriched)

    return combined_rows, by_partition
