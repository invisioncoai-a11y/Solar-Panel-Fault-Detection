"""Deterministic representative selection for verified exact duplicate groups."""

from typing import Dict, List, Tuple

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    RepresentativeSelectionResult,
    UnifiedExactDuplicateGroup,
)

SUPPORTED_STRATEGY = "lowest_original_numeric_image_id"


def _parse_numeric_image_id(sample: DatasetSampleRecord) -> int:
    try:
        return int(sample.original_image_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Sample '{sample.sample_id}' has non-numeric original_image_id "
            f"'{sample.original_image_id}'."
        ) from exc


def select_deterministic_representative(
    group: UnifiedExactDuplicateGroup,
    samples_by_id: Dict[str, DatasetSampleRecord],
    selection_strategy: str = SUPPORTED_STRATEGY,
) -> RepresentativeSelectionResult:
    """Select the single deterministic representative with lowest numeric original_image_id."""
    if selection_strategy != SUPPORTED_STRATEGY:
        raise ValueError(
            f"Unsupported representative selection strategy '{selection_strategy}'. "
            f"Expected '{SUPPORTED_STRATEGY}'."
        )

    if group.member_count < 2 or len(group.sample_ids) != group.member_count:
        raise ValueError(
            f"Duplicate group '{group.unified_group_id}' must contain >= 2 members matching member_count."
        )

    ordered_members: List[Tuple[int, DatasetSampleRecord]] = []
    seen_numeric_ids = set()
    for sid in group.sample_ids:
        sample = samples_by_id.get(sid)
        if sample is None:
            raise ValueError(
                f"Sample '{sid}' from group '{group.unified_group_id}' not found in manifest."
            )
        num_id = _parse_numeric_image_id(sample)
        if num_id in seen_numeric_ids:
            raise ValueError(
                f"Duplicate numeric original_image_id '{num_id}' encountered inside group "
                f"'{group.unified_group_id}'."
            )
        seen_numeric_ids.add(num_id)
        ordered_members.append((num_id, sample))

    # Order-independent deterministic sort by numeric ID, then sample_id as defensive tie-breaker
    ordered_members.sort(key=lambda item: (item[0], item[1].sample_id))

    rep_num, rep_sample = ordered_members[0]
    excluded_samples = [item[1] for item in ordered_members[1:]]
    excluded_ids_str = ", ".join(s.original_image_id for s in excluded_samples)

    rationale = (
        f"Selected original_image_id={rep_num} ({rep_sample.sample_id}) as lowest numeric "
        f"original_image_id among verified exact copies [{', '.join(str(m[0]) for m in ordered_members)}]; "
        f"logically excluded redundant copy IDs [{excluded_ids_str}]."
    )

    return RepresentativeSelectionResult(
        unified_group_id=group.unified_group_id,
        original_class_name=rep_sample.original_class_name,
        binary_label_id=rep_sample.binary_label_id,
        member_count=len(ordered_members),
        representative_sample_id=rep_sample.sample_id,
        representative_image_id=rep_sample.original_image_id,
        representative_filepath=rep_sample.relative_image_path,
        excluded_sample_ids=[s.sample_id for s in excluded_samples],
        excluded_image_ids=[s.original_image_id for s in excluded_samples],
        selection_strategy=selection_strategy,
        selection_rationale=rationale,
    )
