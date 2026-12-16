"""Numeric image ID ordering & contiguous block leakage-risk inspection (no similarity computation)."""

from typing import Dict, List, Tuple

from Contracts.dataset_contracts import DatasetSampleRecord
from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING


def inspect_dataset_ordering(samples: List[DatasetSampleRecord]) -> Dict[str, object]:
    """Audit whether numeric image IDs and filenames occupy contiguous class-specific blocks."""
    numeric_pairs: List[Tuple[int, str, str]] = []
    non_numeric: List[str] = []

    for s in samples:
        if s.original_image_id.isdigit():
            numeric_pairs.append((int(s.original_image_id), s.original_class_name, s.sample_id))
        else:
            non_numeric.append(s.original_image_id)

    numeric_pairs.sort(key=lambda t: t[0])
    all_ids = [t[0] for t in numeric_pairs]
    globally_contiguous = (
        len(all_ids) > 0
        and all_ids[0] == 0
        and all_ids[-1] == len(all_ids) - 1
        and all(all_ids[i] + 1 == all_ids[i + 1] for i in range(len(all_ids) - 1))
    )

    by_class: Dict[str, List[int]] = {c: [] for c in IMMUTABLE_CLASS_MAPPING.keys()}
    for nid, cname, _ in numeric_pairs:
        by_class.setdefault(cname, []).append(nid)

    class_ranges: List[Dict[str, object]] = []
    all_single_block = True
    for cls_name, cls_id in IMMUTABLE_CLASS_MAPPING.items():
        ids = sorted(by_class.get(cls_name, []))
        if not ids:
            continue
        blocks: List[List[int]] = []
        start = prev = ids[0]
        for x in ids[1:]:
            if x == prev + 1:
                prev = x
            else:
                blocks.append([start, prev])
                start = prev = x
        blocks.append([start, prev])
        if len(blocks) != 1:
            all_single_block = False
        class_ranges.append(
            {
                "class_id": cls_id,
                "original_class_name": cls_name,
                "count": len(ids),
                "min_id": ids[0],
                "max_id": ids[-1],
                "span": ids[-1] - ids[0] + 1,
                "num_contiguous_blocks": len(blocks),
                "contiguous_blocks": blocks,
            }
        )

    class_ranges.sort(key=lambda r: int(r["min_id"]))
    transitions = 0
    for i in range(len(numeric_pairs) - 1):
        if numeric_pairs[i][1] != numeric_pairs[i + 1][1]:
            transitions += 1

    leakage_risk = all_single_block and len(class_ranges) > 1
    return {
        "total_numeric_ids": len(numeric_pairs),
        "non_numeric_ids_count": len(non_numeric),
        "globally_contiguous_0_to_n_minus_1": globally_contiguous,
        "all_classes_single_contiguous_block": all_single_block,
        "class_transitions_along_id_order": transitions,
        "sequential_order_label_leakage_risk": leakage_risk,
        "class_id_ranges": class_ranges,
        "warning_note": (
            "Numeric IDs & filenames occupy strictly contiguous class blocks; sequential slicing leaks class & scene order. "
            "Never use image IDs or filenames as predictive features."
        ),
    }
