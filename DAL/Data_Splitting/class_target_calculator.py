"""Target count calculator using Hamilton/largest-remainder apportionment across train/val/test."""

from typing import Dict, Tuple

from DAL.Dataset_Loading.label_encoder import ID_TO_CLASS_NAME, IMMUTABLE_CLASS_MAPPING

PARTITIONS = ("train", "validation", "test")


def _apportion_integer(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    """Apportion integer `total` strictly to exact partition sums preserving `sum == total`."""
    exact = {p: total * ratios[p] for p in PARTITIONS}
    floors = {p: int(exact[p]) for p in PARTITIONS}
    remainder = total - sum(floors.values())
    order = sorted(PARTITIONS, key=lambda p: (-(exact[p] - floors[p]), PARTITIONS.index(p)))
    for i in range(remainder):
        floors[order[i]] += 1
    return floors


def compute_target_allocations(
    class_totals: Dict[str, int],
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, int]]:
    """Compute exact per-class and overall partition target sample counts."""
    ratios = {
        "train": train_ratio,
        "validation": validation_ratio,
        "test": test_ratio,
    }
    per_class_targets: Dict[str, Dict[str, int]] = {}
    for cid in sorted(ID_TO_CLASS_NAME.keys()):
        cname = ID_TO_CLASS_NAME[cid]
        cnt = int(class_totals.get(cname, 0))
        per_class_targets[cname] = _apportion_integer(cnt, ratios)

    total_samples = sum(class_totals.values())
    overall_targets = _apportion_integer(total_samples, ratios)
    return per_class_targets, overall_targets
