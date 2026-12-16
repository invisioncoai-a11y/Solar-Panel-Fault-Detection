"""Structured quality issue registry distinguishing structural errors, warnings, and limitations."""

from typing import Dict, List

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetInspectionConfig,
    DatasetQualityIssue,
    ImageQualityRecord,
    ManifestValidationResult,
)


def build_quality_issue_registry(
    acq_config: DatasetAcquisitionConfig,
    insp_config: DatasetInspectionConfig,
    manifest_validation: ManifestValidationResult,
    annotation_audit: Dict[str, object],
    quality_records: List[ImageQualityRecord],
    ordering_analysis: Dict[str, object],
    imbalance_analysis: Dict[str, object],
) -> List[DatasetQualityIssue]:
    """Compile all integrity errors, diagnostic quality candidates, and dataset limitations."""
    issues: List[DatasetQualityIssue] = []
    idx = 0

    def _add(
        sample_id,
        class_name,
        category: str,
        severity: str,
        description: str,
        observed: str,
        expected: str,
        method: str,
        confirmation: str,
        action: str,
    ) -> None:
        nonlocal idx
        idx += 1
        issues.append(
            DatasetQualityIssue(
                issue_id=f"QI_{idx:05d}",
                dataset_version=insp_config.expected_dataset_version,
                sample_id=sample_id,
                original_class_name=class_name,
                issue_category=category,
                severity=severity,
                description=description,
                observed_value=observed,
                expected_value=expected,
                detection_method=method,
                confirmation_status=confirmation,
                recommended_future_action=action,
            )
        )

    for err in manifest_validation.errors:
        _add(
            None, None, "critical_integrity_failure", "critical", err,
            "failed", "valid_manifest", "manifest_validator", "confirmed_error",
            "Re-verify original archive and Phase 4.2 manifest before proceeding."
        )

    if not annotation_audit.get("schema_valid", True):
        _add(
            None, None, "annotation_validation_error", "error",
            "Annotation schema or label-encoding inconsistencies detected.",
            str(annotation_audit), "schema_valid=True", "annotation_quality_inspector",
            "confirmed_error", "Inspect invalid annotation entries prior to Phase 4.4."
        )

    flag_descriptions = {
        "corrupted": ("structural_validation_error", "error", "Failed JPEG image decode.", "confirmed_error", "Quarantine/exclude unreadable image."),
        "empty_file": ("structural_validation_error", "error", "Zero-byte image file.", "confirmed_error", "Quarantine/exclude empty file."),
        "constant": ("image_quality_warning", "warning", "Zero-variance constant image intensity.", "diagnostic_candidate", "Retain for inspection; verify in preprocessing ablation."),
        "completely_black": ("image_quality_warning", "warning", "All pixels <= black threshold (0).", "diagnostic_candidate", "Inspect for offline module vs sensor dropout."),
        "completely_white": ("image_quality_warning", "warning", "All pixels >= white threshold (255).", "diagnostic_candidate", "Inspect for saturated thermal fault."),
        "low_contrast": ("image_quality_warning", "warning", "Low RMS/Michelson contrast diagnostic candidate.", "diagnostic_candidate", "Do NOT drop; expected in healthy No-Anomaly panels."),
        "high_contrast": ("image_quality_warning", "warning", "High RMS contrast candidate (> high_contrast_rms_threshold).", "diagnostic_candidate", "Expected in intense Hot-Spot/Cracking faults."),
        "underexposed_candidate": ("statistical_outlier_candidate", "info", "Low mean intensity candidate.", "diagnostic_candidate", "Keep intact; preserve global brightness for Offline-Module."),
        "overexposed_candidate": ("statistical_outlier_candidate", "info", "High mean intensity candidate.", "diagnostic_candidate", "Keep intact; may indicate multi-cell heating."),
        "low_dynamic_range": ("image_quality_warning", "warning", "Low intensity range (< low_dynamic_range_threshold).", "diagnostic_candidate", "Keep intact; test contrast sensitivity in Phase 7."),
        "high_clipping_candidate": ("image_quality_warning", "warning", "High 0/255 saturation proportion.", "diagnostic_candidate", "Note sensor saturation risk during preprocessing."),
        "jpeg_artifact_candidate": ("image_quality_warning", "warning", "Elevated 8x8 JPEG block-boundary gradient ratio.", "diagnostic_candidate", "Test conservative denoising ablation in Phase 7."),
    }

    flag_counts: Dict[str, int] = {}
    for qr in quality_records:
        for fl in qr.quality_flags:
            flag_counts[fl] = flag_counts.get(fl, 0) + 1
            if fl in ("corrupted", "empty_file", "constant", "completely_black", "completely_white"):
                cat, sev, desc, conf, act = flag_descriptions[fl]
                _add(
                    qr.sample_id, qr.original_class_name, cat, sev, desc,
                    f"flags={qr.quality_flags}", "clean", "image_quality_inspector", conf, act
                )

    for fl, cnt in sorted(flag_counts.items()):
        if fl not in ("corrupted", "empty_file", "constant", "completely_black", "completely_white"):
            cat, sev, desc, conf, act = flag_descriptions.get(
                fl, ("image_quality_warning", "warning", fl, "diagnostic_candidate", "Review diagnostic indicator.")
            )
            _add(
                None, None, cat, sev,
                f"{desc} Aggregated diagnostic candidate count across dataset.",
                f"count={cnt}", "diagnostic_threshold_only", "image_quality_inspector", conf, act
            )

    if ordering_analysis.get("sequential_order_label_leakage_risk", False):
        _add(
            None, None, "potential_methodological_risk", "warning",
            "Contiguous class-specific numeric image ID ordering detected.",
            f"blocks={len(ordering_analysis.get('class_id_ranges', []))}",
            "non_contiguous_independent_ids", "dataset_ordering_inspector",
            "confirmed_risk", "Never split sequentially by ID or use filenames/IDs as features."
        )

    mc_ratio = imbalance_analysis.get("multiclass_imbalance_ratio", 0.0)
    _add(
        None, None, "potential_methodological_risk", "warning",
        "Severe 12-class imbalance requires Macro-F1 and leakage-free class weighting.",
        f"ratio={mc_ratio}:1", "balanced_classes", "class_imbalance_analyzer",
        "confirmed_characteristic", "Evaluate with Macro-F1 and train-only imbalance methods."
    )

    _add(
        None, None, "documented_dataset_limitation", "info",
        "Images are non-radiometric 8-bit grayscale IR (no physical Celsius calibration) from mixed UAV & manned aircraft without farm/flight IDs.",
        f"modality={acq_config.modality}; provenance={acq_config.acquisition_provenance}",
        "calibrated_provenance_tagged", "metadata_provenance_audit",
        "confirmed_limitation", "Never convert pixels to Celsius or claim farm-level generalization."
    )
    return issues
