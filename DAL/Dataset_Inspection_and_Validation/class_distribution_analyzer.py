"""Class distribution analyzer for original 12-class and binary task formulations."""

from typing import Dict, List

from Contracts.dataset_contracts import ClassDistributionRecord, DatasetSampleRecord
from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING, NORMAL_CLASS_NAME


def analyze_class_distribution(
    samples: List[DatasetSampleRecord],
    expected_class_counts: Dict[str, int],
) -> List[ClassDistributionRecord]:
    """Compute immutable class counts, shares, and deltas against verified Phase 1 counts."""
    counts: Dict[str, int] = {cls_name: 0 for cls_name in IMMUTABLE_CLASS_MAPPING.keys()}
    for s in samples:
        if s.original_class_name in counts:
            counts[s.original_class_name] += 1

    total = max(1, len(samples))
    anomaly_total = sum(cnt for cname, cnt in counts.items() if cname != NORMAL_CLASS_NAME)
    rows: List[ClassDistributionRecord] = []

    for cls_name, cls_id in IMMUTABLE_CLASS_MAPPING.items():
        cnt = counts.get(cls_name, 0)
        expected = expected_class_counts.get(cls_name, cnt)
        is_normal = cls_name == NORMAL_CLASS_NAME
        pct_total = round((cnt / float(total)) * 100.0, 4)
        pct_anom = None if is_normal or anomaly_total == 0 else round((cnt / float(anomaly_total)) * 100.0, 4)
        rows.append(
            ClassDistributionRecord(
                class_id=cls_id,
                original_class_name=cls_name,
                binary_label="Normal (0)" if is_normal else "Anomaly (1)",
                count=cnt,
                expected_count=expected,
                delta=cnt - expected,
                percentage_of_total=pct_total,
                percentage_of_anomalies=pct_anom,
            )
        )
    return rows
