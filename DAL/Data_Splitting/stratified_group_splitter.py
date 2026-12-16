"""Deterministic constrained stratified group splitter preserving atomic similarity groups."""

from dataclasses import dataclass
import random
from typing import Dict, List, Tuple

from Contracts.dataset_contracts import (
    DatasetSplittingConfig,
    GroupPartitionAssignment,
)
from DAL.Data_Splitting.class_target_calculator import (
    PARTITIONS,
    compute_target_allocations,
)
from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING

ALGORITHM_NAME = "constrained_greedy_stratified_group_balancer_v1"


@dataclass(frozen=True)
class GroupSplitResult:
    """Partition allocation across atomic similarity groups."""

    algorithm_name: str
    group_assignments: List[GroupPartitionAssignment]
    partition_of_group: Dict[str, str]
    per_class_targets: Dict[str, Dict[str, int]]
    overall_targets: Dict[str, int]


def assign_groups_stratified(
    clean_rows: List[Dict[str, str]],
    split_config: DatasetSplittingConfig,
) -> GroupSplitResult:
    """Assign every similarity group atomically balancing global, 12-class, binary & minority ratios."""
    members_by_gid: Dict[str, List[Dict[str, str]]] = {}
    class_totals: Dict[str, int] = {c: 0 for c in IMMUTABLE_CLASS_MAPPING}

    for row in clean_rows:
        gid = row["similarity_group_id"].strip()
        cname = row["original_class_name"].strip()
        class_totals[cname] += 1
        members_by_gid.setdefault(gid, []).append(row)

    per_class_targets, overall_targets = compute_target_allocations(
        class_totals=class_totals,
        train_ratio=split_config.train_ratio,
        validation_ratio=split_config.validation_ratio,
        test_ratio=split_config.test_ratio,
    )

    # Sort classes from rarest to most common so minority classes are allocated carefully first
    class_rarity = sorted(
        (c for c in IMMUTABLE_CLASS_MAPPING if class_totals[c] > 0),
        key=lambda c: (class_totals[c], IMMUTABLE_CLASS_MAPPING[c]),
    )
    rarity_rank = {c: i for i, c in enumerate(class_rarity)}

    rng = random.Random(split_config.random_seed)

    multi_groups: List[Tuple[str, List[Dict[str, str]]]] = []
    singletons_by_class: Dict[str, List[Tuple[str, List[Dict[str, str]]]]] = {c: [] for c in class_totals}

    for gid in sorted(members_by_gid.keys()):
        mems = sorted(members_by_gid[gid], key=lambda r: (int(r["original_image_id"]), r["original_sample_id"]))
        if len(mems) > 1:
            multi_groups.append((gid, mems))
        else:
            cname = mems[0]["original_class_name"].strip()
            singletons_by_class[cname].append((gid, mems))

    # Deterministically sort multi-member groups: largest first, rarest internal class first, gid
    def _multi_key(item: Tuple[str, List[Dict[str, str]]]) -> Tuple[int, int, str]:
        gid, mems = item
        min_rank = min(rarity_rank[m["original_class_name"].strip()] for m in mems)
        return (-len(mems), min_rank, gid)

    multi_groups.sort(key=_multi_key)

    # Deterministically shuffle singletons within each class block using configured seed
    ordered_queue: List[Tuple[str, List[Dict[str, str]]]] = list(multi_groups)
    for cname in class_rarity:
        blk = list(singletons_by_class[cname])
        rng.shuffle(blk)
        ordered_queue.extend(blk)

    curr_class_counts: Dict[str, Dict[str, int]] = {
        p: {c: 0 for c in IMMUTABLE_CLASS_MAPPING} for p in PARTITIONS
    }
    curr_part_counts: Dict[str, int] = {p: 0 for p in PARTITIONS}
    partition_of_group: Dict[str, str] = {}
    group_assignments: List[GroupPartitionAssignment] = []

    for gid, mems in ordered_queue:
        grp_cls_vec: Dict[str, int] = {}
        for m in mems:
            cn = m["original_class_name"].strip()
            grp_cls_vec[cn] = grp_cls_vec.get(cn, 0) + 1

        # Score candidate partitions minimizing marginal proportional L2 error change + capacity overflow
        best_part = None
        best_score = None
        for p in PARTITIONS:
            delta_cls_cost = 0.0
            for cname, add in grp_cls_vec.items():
                tgt = per_class_targets[cname][p]
                cur = curr_class_counts[p][cname]
                if tgt > 0:
                    ftgt = float(tgt)
                    err_before = (((cur - tgt) / ftgt) ** 2) * (1.5 if cur > tgt else 1.0)
                    err_after = ((((cur + add) - tgt) / ftgt) ** 2) * (1.5 if (cur + add) > tgt else 1.0)
                    delta_cls_cost += (err_after - err_before)
                    if cur == 0 and add > 0:
                        # Strong priority to populate every required class in each partition
                        delta_cls_cost -= 2.0
                else:
                    delta_cls_cost += 100.0 * add

            part_tgt = max(1.0, float(overall_targets[p]))
            p_cur = curr_part_counts[p]
            p_err_before = ((p_cur - part_tgt) / part_tgt) ** 2
            p_err_after = (((p_cur + len(mems)) - part_tgt) / part_tgt) ** 2
            score = delta_cls_cost + 0.25 * (p_err_after - p_err_before)

            tie_key = (round(score, 12), -(overall_targets[p] - curr_part_counts[p]), PARTITIONS.index(p))
            if best_score is None or tie_key < best_score:
                best_score = tie_key
                best_part = p

        assert best_part is not None
        partition_of_group[gid] = best_part
        curr_part_counts[best_part] += len(mems)
        for cn, cnt in grp_cls_vec.items():
            curr_class_counts[best_part][cn] += cnt

        distinct_bins = {int(m["binary_label_id"]) for m in mems}
        group_assignments.append(
            GroupPartitionAssignment(
                similarity_group_id=gid,
                partition=best_part,
                member_count=len(mems),
                is_mixed_class=(len(grp_cls_vec) > 1),
                is_mixed_binary=(len(distinct_bins) > 1),
                class_counts=grp_cls_vec,
                image_ids=[m["original_image_id"].strip() for m in mems],
                sample_ids=[m["original_sample_id"].strip() for m in mems],
            )
        )

    group_assignments.sort(key=lambda g: (PARTITIONS.index(g.partition), -g.member_count, g.similarity_group_id))
    return GroupSplitResult(
        algorithm_name=ALGORITHM_NAME,
        group_assignments=group_assignments,
        partition_of_group=partition_of_group,
        per_class_targets=per_class_targets,
        overall_targets=overall_targets,
    )
