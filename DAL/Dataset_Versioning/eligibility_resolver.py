"""Eligibility resolver translating Phase 4.5 manifests cleanly into retain/exclude maps."""

from dataclasses import dataclass
from typing import Dict, List, Set

from Contracts.dataset_contracts import DatasetSampleRecord, DatasetVersioningConfig


@dataclass(frozen=True)
class ResolvedEligibilitySet:
    """Verified retained and excluded sample subsets derived strictly from Phase 4.5 decisions."""

    retained_sample_ids: List[str]
    retained_set: Set[str]
    excluded_sample_ids: List[str]
    excluded_set: Set[str]
    retention_by_sid: Dict[str, Dict[str, str]]
    exclusion_by_sid: Dict[str, Dict[str, str]]


def resolve_eligibility(
    samples_by_id: Dict[str, DatasetSampleRecord],
    eligible_manifest_rows: List[Dict[str, str]],
    excluded_manifest_rows: List[Dict[str, str]],
    ver_config: DatasetVersioningConfig,
) -> ResolvedEligibilitySet:
    """Verify mutual exclusivity, exhaustive 20k coverage, and exact counts without new exclusions."""
    ret_map: Dict[str, Dict[str, str]] = {}
    ret_ids: List[str] = []
    for row in eligible_manifest_rows:
        sid = row["original_sample_id"].strip()
        if sid not in samples_by_id:
            raise ValueError(f"Eligible manifest references unknown sample '{sid}'.")
        if sid in ret_map:
            raise ValueError(f"Duplicate sample '{sid}' in eligible manifest.")
        if row["eligibility_decision"].strip() != "RETAIN":
            raise ValueError(f"Non-RETAIN row '{sid}' inside eligible manifest.")
        ret_map[sid] = row
        ret_ids.append(sid)

    exc_map: Dict[str, Dict[str, str]] = {}
    exc_ids: List[str] = []
    for row in excluded_manifest_rows:
        sid = row["original_sample_id"].strip()
        if sid not in samples_by_id:
            raise ValueError(f"Excluded manifest references unknown sample '{sid}'.")
        if sid in exc_map:
            raise ValueError(f"Duplicate sample '{sid}' in excluded manifest.")
        if row["exclusion_decision"].strip() != "EXCLUDE":
            raise ValueError(f"Non-EXCLUDE row '{sid}' inside excluded manifest.")
        exc_map[sid] = row
        exc_ids.append(sid)

    ret_set = set(ret_ids)
    exc_set = set(exc_ids)
    if ret_set & exc_set:
        raise ValueError("Retained and excluded sample sets overlap.")
    if (ret_set | exc_set) != set(samples_by_id.keys()):
        raise ValueError("Retained + excluded sets do not cover all original samples.")
    if len(ret_ids) != ver_config.expected_eligible_count:
        raise ValueError(
            f"Retained count {len(ret_ids)} != expected_eligible_count {ver_config.expected_eligible_count}."
        )
    if len(exc_ids) != ver_config.expected_excluded_count:
        raise ValueError(
            f"Excluded count {len(exc_ids)} != expected_excluded_count {ver_config.expected_excluded_count}."
        )

    ret_ids.sort(key=lambda s: (int(samples_by_id[s].original_image_id), s))
    exc_ids.sort(key=lambda s: (int(samples_by_id[s].original_image_id), s))
    return ResolvedEligibilitySet(
        retained_sample_ids=ret_ids,
        retained_set=ret_set,
        excluded_sample_ids=exc_ids,
        excluded_set=exc_set,
        retention_by_sid=ret_map,
        exclusion_by_sid=exc_map,
    )
