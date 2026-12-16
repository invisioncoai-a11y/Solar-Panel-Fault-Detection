"""Statistical analyzer summarizing multiclass, binary, target deviation & group distributions."""

from dataclasses import dataclass
from typing import Any, Dict, List

from DAL.Data_Splitting.class_target_calculator import PARTITIONS
from DAL.Data_Splitting.stratified_group_splitter import GroupSplitResult
from DAL.Dataset_Loading.label_encoder import ID_TO_CLASS_NAME, IMMUTABLE_CLASS_MAPPING


@dataclass(frozen=True)
class SplitDistributionSummary:
    """Precomputed class, binary, group & deviation summaries across partitions."""

    partition_counts: Dict[str, int]
    class_distribution_by_split: Dict[str, Dict[str, int]]
    binary_distribution_by_split: Dict[str, Dict[str, int]]
    class_distribution_rows: List[Dict[str, Any]]
    binary_distribution_rows: List[Dict[str, Any]]
    group_distribution_rows: List[Dict[str, Any]]
    max_class_proportion_deviation: float


def analyze_split_distributions(
    by_partition: Dict[str, List[Dict[str, str]]],
    group_split: GroupSplitResult,
) -> SplitDistributionSummary:
    """Compute exact per-class, binary, group, and target-deviation tables."""
    part_counts = {p: len(by_partition[p]) for p in PARTITIONS}
    total_elig = sum(part_counts.values())

    class_dist: Dict[str, Dict[str, int]] = {
        p: {c: 0 for c in IMMUTABLE_CLASS_MAPPING} for p in PARTITIONS
    }
    bin_dist: Dict[str, Dict[str, int]] = {
        p: {"Normal": 0, "Anomaly": 0} for p in PARTITIONS
    }

    for p in PARTITIONS:
        for row in by_partition[p]:
            class_dist[p][row["original_class_name"].strip()] += 1
            b_name = "Normal" if int(row["binary_label_id"]) == 0 else "Anomaly"
            bin_dist[p][b_name] += 1

    class_rows: List[Dict[str, Any]] = []
    max_prop_dev = 0.0
    for cid in sorted(ID_TO_CLASS_NAME.keys()):
        cname = ID_TO_CLASS_NAME[cid]
        tot_c = sum(class_dist[p][cname] for p in PARTITIONS)
        tr_n = class_dist["train"][cname]
        va_n = class_dist["validation"][cname]
        te_n = class_dist["test"][cname]
        tgt = group_split.per_class_targets[cname]

        if tot_c > 0:
            dev_tr = abs((tr_n / tot_c) - (tgt["train"] / tot_c))
            dev_va = abs((va_n / tot_c) - (tgt["validation"] / tot_c))
            dev_te = abs((te_n / tot_c) - (tgt["test"] / tot_c))
            max_dev_c = max(dev_tr, dev_va, dev_te)
            if max_dev_c > max_prop_dev:
                max_prop_dev = max_dev_c
        else:
            max_dev_c = 0.0

        class_rows.append({
            "class_id": cid,
            "original_class_name": cname,
            "total": tot_c,
            "train_actual": tr_n,
            "train_target": tgt["train"],
            "train_diff": tr_n - tgt["train"],
            "validation_actual": va_n,
            "validation_target": tgt["validation"],
            "validation_diff": va_n - tgt["validation"],
            "test_actual": te_n,
            "test_target": tgt["test"],
            "test_diff": te_n - tgt["test"],
            "max_proportion_deviation": round(max_dev_c, 6),
        })

    bin_rows: List[Dict[str, Any]] = []
    for bid, bname in ((0, "Normal"), (1, "Anomaly")):
        tot_b = sum(bin_dist[p][bname] for p in PARTITIONS)
        tr_b = bin_dist["train"][bname]
        va_b = bin_dist["validation"][bname]
        te_b = bin_dist["test"][bname]
        bin_rows.append({
            "binary_label_id": bid,
            "binary_class_name": bname,
            "total": tot_b,
            "train_count": tr_b,
            "validation_count": va_b,
            "test_count": te_b,
            "train_pct": round((tr_b / tot_b * 100.0) if tot_b else 0.0, 4),
            "validation_pct": round((va_b / tot_b * 100.0) if tot_b else 0.0, 4),
            "test_pct": round((te_b / tot_b * 100.0) if tot_b else 0.0, 4),
        })

    grp_rows: List[Dict[str, Any]] = []
    for p in PARTITIONS:
        p_grps = [g for g in group_split.group_assignments if g.partition == p]
        sings = sum(1 for g in p_grps if g.member_count == 1)
        multis = len(p_grps) - sings
        mix_cls = sum(1 for g in p_grps if g.is_mixed_class)
        mix_bin = sum(1 for g in p_grps if g.is_mixed_binary)
        max_sz = max((g.member_count for g in p_grps), default=0)
        grp_rows.append({
            "partition": p,
            "sample_count": part_counts[p],
            "target_sample_count": group_split.overall_targets[p],
            "sample_share_pct": round((part_counts[p] / total_elig * 100.0) if total_elig else 0.0, 4),
            "total_groups": len(p_grps),
            "singleton_groups": sings,
            "multi_member_groups": multis,
            "mixed_class_groups": mix_cls,
            "mixed_binary_groups": mix_bin,
            "largest_group_size": max_sz,
        })

    return SplitDistributionSummary(
        partition_counts=part_counts,
        class_distribution_by_split=class_dist,
        binary_distribution_by_split=bin_dist,
        class_distribution_rows=class_rows,
        binary_distribution_rows=bin_rows,
        group_distribution_rows=grp_rows,
        max_class_proportion_deviation=round(max_prop_dev, 6),
    )
