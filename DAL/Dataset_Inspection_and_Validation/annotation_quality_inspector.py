"""Annotation schema, taxonomy, and deterministic encoding verification."""

from typing import Dict, List

from Contracts.dataset_contracts import DatasetAcquisitionConfig, DatasetSampleRecord
from DAL.Dataset_Loading.label_encoder import (
    IMMUTABLE_CLASS_MAPPING,
    encode_binary_label,
    encode_multiclass_label,
)


def inspect_annotation_quality(
    samples: List[DatasetSampleRecord],
    acq_config: DatasetAcquisitionConfig,
) -> Dict[str, object]:
    """Audit annotation completeness and label encoding consistency (schema != semantic truth)."""
    allowed = set(acq_config.class_taxonomy)
    missing_or_empty = 0
    unknown_classes = 0
    multiclass_mismatch = 0
    binary_mismatch = 0
    invalid_sample_refs = 0
    invalid_ann_flags = 0

    for s in samples:
        if not s.annotation_valid:
            invalid_ann_flags += 1
        if not s.original_image_id or not s.relative_image_path or not s.original_class_name:
            missing_or_empty += 1
        if s.sample_id != f"ISM_{s.original_image_id}":
            invalid_sample_refs += 1
        if s.original_class_name not in allowed or s.original_class_name not in IMMUTABLE_CLASS_MAPPING:
            unknown_classes += 1
            continue
        if s.multiclass_label_id != encode_multiclass_label(s.original_class_name):
            multiclass_mismatch += 1
        if s.binary_label_id != encode_binary_label(s.original_class_name):
            binary_mismatch += 1

    total_errors = (
        missing_or_empty + unknown_classes + multiclass_mismatch + binary_mismatch
        + invalid_sample_refs + invalid_ann_flags
    )
    return {
        "total_records": len(samples),
        "complete_annotation_coverage": len(samples) == acq_config.expected_annotation_count and missing_or_empty == 0,
        "valid_annotation_count": len(samples) - invalid_ann_flags,
        "missing_or_empty_labels": missing_or_empty,
        "unknown_class_labels": unknown_classes,
        "multiclass_encoding_mismatches": multiclass_mismatch,
        "binary_encoding_mismatches": binary_mismatch,
        "invalid_sample_references": invalid_sample_refs,
        "schema_valid": total_errors == 0,
        "semantic_correctness_guarantee": (
            "Schema validity does NOT guarantee semantic correctness of original labels "
            "(6 cross-class duplicate conflicts remain uncleaned in original_20000 for Phase 4.4-4.5)."
        ),
    }
