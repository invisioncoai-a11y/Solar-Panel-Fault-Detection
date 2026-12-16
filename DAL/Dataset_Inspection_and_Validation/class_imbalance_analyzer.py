"""Class imbalance ratios and distribution entropy analysis (read-only)."""

import math
from typing import Dict, List

from Contracts.dataset_contracts import ClassDistributionRecord
from DAL.Dataset_Loading.label_encoder import NORMAL_CLASS_NAME


def analyze_class_imbalance(records: List[ClassDistributionRecord]) -> Dict[str, object]:
    """Compute multiclass, anomaly-only, and binary imbalance ratios and entropy."""
    non_zero = [r for r in records if r.count > 0]
    total = sum(r.count for r in records)

    if not non_zero or total == 0:
        return {
            "total_samples": 0,
            "multiclass_imbalance_ratio": 0.0,
            "anomaly_only_imbalance_ratio": 0.0,
            "binary_imbalance_ratio": 0.0,
            "class_entropy_bits": 0.0,
            "normalized_class_entropy": 0.0,
        }

    majority = max(non_zero, key=lambda r: r.count)
    minority = min(non_zero, key=lambda r: r.count)
    mc_ratio = round(majority.count / float(minority.count), 4)

    anomalies = [r for r in non_zero if r.original_class_name != NORMAL_CLASS_NAME]
    anom_maj = max(anomalies, key=lambda r: r.count) if anomalies else None
    anom_min = min(anomalies, key=lambda r: r.count) if anomalies else None
    anom_ratio = round(anom_maj.count / float(anom_min.count), 4) if anom_maj and anom_min else 0.0

    normal_cnt = sum(r.count for r in records if r.original_class_name == NORMAL_CLASS_NAME)
    anomaly_cnt = total - normal_cnt
    bin_ratio = (
        round(max(normal_cnt, anomaly_cnt) / float(min(normal_cnt, anomaly_cnt)), 4)
        if min(normal_cnt, anomaly_cnt) > 0
        else 0.0
    )

    probs = [r.count / float(total) for r in non_zero]
    entropy_bits = -sum(p * math.log2(p) for p in probs)
    max_entropy = math.log2(len(records)) if len(records) > 1 else 1.0
    norm_entropy = entropy_bits / max_entropy if max_entropy > 0 else 0.0

    return {
        "total_samples": total,
        "num_classes": len(records),
        "binary_distribution": {"Normal": normal_cnt, "Anomaly": anomaly_cnt},
        "binary_imbalance_ratio": bin_ratio,
        "majority_class": {"name": majority.original_class_name, "count": majority.count},
        "minority_class": {"name": minority.original_class_name, "count": minority.count},
        "multiclass_imbalance_ratio": mc_ratio,
        "anomaly_majority_class": {"name": anom_maj.original_class_name, "count": anom_maj.count} if anom_maj else None,
        "anomaly_minority_class": {"name": anom_min.original_class_name, "count": anom_min.count} if anom_min else None,
        "anomaly_only_imbalance_ratio": anom_ratio,
        "class_entropy_bits": round(entropy_bits, 6),
        "max_possible_entropy_bits": round(max_entropy, 6),
        "normalized_class_entropy": round(norm_entropy, 6),
    }
