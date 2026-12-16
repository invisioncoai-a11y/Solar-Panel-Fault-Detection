"""Similarity group integrator linking Phase 4.6 primary groups into clean_19972."""

from dataclasses import dataclass
from typing import Dict, List, Set

from Contracts.dataset_contracts import DatasetVersioningConfig


@dataclass(frozen=True)
class IntegratedSimilarityGroups:
    """Verified per-sample and group-level similarity tables for the clean version."""

    assignment_by_sid: Dict[str, Dict[str, str]]
    assignment_rows: List[Dict[str, str]]
    group_rows: List[Dict[str, str]]
    group_member_rows: List[Dict[str, str]]
    accepted_edge_rows: List[Dict[str, str]]
    total_groups: int
    singleton_groups: int
    multi_member_groups: int
    mixed_label_groups: int


def integrate_similarity_groups(
    retained_set: Set[str],
    similarity_assignment_rows: List[Dict[str, str]],
    similarity_group_rows: List[Dict[str, str]],
    similarity_group_member_rows: List[Dict[str, str]],
    accepted_edge_rows: List[Dict[str, str]],
    ver_config: DatasetVersioningConfig,
) -> IntegratedSimilarityGroups:
    """Integrate Phase 4.6 primary grouping assignments ensuring 1-to-1 coverage of retained samples."""
    asgn_by_sid: Dict[str, Dict[str, str]] = {}
    for row in similarity_assignment_rows:
        sid = row["original_sample_id"].strip()
        if sid not in retained_set:
            raise ValueError(f"Similarity assignment references non-retained sample '{sid}'.")
        if sid in asgn_by_sid:
            raise ValueError(f"Multiple similarity group assignments for retained sample '{sid}'.")
        asgn_by_sid[sid] = row

    if set(asgn_by_sid.keys()) != retained_set:
        raise ValueError(
            f"Similarity assignments ({len(asgn_by_sid)}) do not match retained set ({len(retained_set)})."
        )

    singletons = sum(1 for g in similarity_group_rows if str(g["is_singleton"]).strip().lower() == "true")
    multi_grps = len(similarity_group_rows) - singletons
    mixed_grps = sum(
        1
        for g in similarity_group_rows
        if str(g["is_singleton"]).strip().lower() != "true"
        and str(g["is_mixed_class"]).strip().lower() == "true"
    )

    if len(accepted_edge_rows) != ver_config.expected_accepted_edge_count:
        raise ValueError(
            f"Accepted edge count {len(accepted_edge_rows)} != expected {ver_config.expected_accepted_edge_count}."
        )

    return IntegratedSimilarityGroups(
        assignment_by_sid=asgn_by_sid,
        assignment_rows=sorted(
            similarity_assignment_rows,
            key=lambda r: (int(r["original_image_id"]), r["original_sample_id"]),
        ),
        group_rows=similarity_group_rows,
        group_member_rows=similarity_group_member_rows,
        accepted_edge_rows=accepted_edge_rows,
        total_groups=len(similarity_group_rows),
        singleton_groups=singletons,
        multi_member_groups=multi_grps,
        mixed_label_groups=mixed_grps,
    )
