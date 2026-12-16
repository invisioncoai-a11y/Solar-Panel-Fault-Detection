"""Atomic artifact persistence for N1-N7 pipelines and normalization comparison reports."""

import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from Contracts.feature_contracts import (
    NormalizationConfig,
    NormalizationPipelineResult,
    PipelineRegistryEntry,
)
from DAL.Data_Preprocessing.Normalization.normalization_validator import (
    NormalizationSampleValidation,
)
from Utilities.io_utils import atomic_write_json, atomic_write_text


def _csv_str(headers: List[str], rows: List[List[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _check_existing_compatibility(
    out_dir: Path,
    nrm_config: NormalizationConfig,
    pipeline_id: str,
    preprocessing_fingerprint: str,
) -> None:
    if nrm_config.allow_incompatible_overwrite:
        return
    meta_p = out_dir / "preprocessing_metadata.json"
    if not meta_p.is_file():
        return
    prev = json.loads(meta_p.read_text(encoding="utf-8"))
    mismatches: List[str] = []
    for key, expected in (
        ("dataset_version", nrm_config.dataset_version),
        ("split_version", nrm_config.split_version),
        ("pipeline_id", pipeline_id),
        ("preprocessing_fingerprint", preprocessing_fingerprint),
    ):
        old_v = prev.get(key)
        if old_v is not None and str(old_v) != str(expected):
            mismatches.append(f"{key}: existing='{old_v}' != current='{expected}'")
    if mismatches:
        raise RuntimeError(
            f"Incompatible existing normalization artifacts at '{out_dir}' ({'; '.join(mismatches)}). "
            "Refusing silent overwrite."
        )


def persist_pipeline_normalization_artifacts(
    out_dir: Path,
    nrm_config: NormalizationConfig,
    entry: PipelineRegistryEntry,
    manifest_rows: List[Dict[str, Any]],
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    validation_records: List[NormalizationSampleValidation],
    summary_payload: Dict[str, Any],
    source_fingerprints: Dict[str, str],
    fit_scope_report: Dict[str, Any],
    test_access_report: Dict[str, Any],
    preprocessing_fingerprint: str,
) -> List[str]:
    """Persist all 11 canonical artifacts for one N1-N7 normalization pipeline atomically."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_existing_compatibility(out_dir, nrm_config, entry.pipeline_id, preprocessing_fingerprint)

    written: List[str] = []

    def _w_text(fname: str, txt: str) -> None:
        p = out_dir / fname
        atomic_write_text(p, txt)
        written.append(str(p))

    def _w_json(fname: str, obj: Any) -> None:
        p = out_dir / fname
        atomic_write_json(p, obj)
        written.append(str(p))

    man_hdrs = [
        "original_sample_id", "original_image_id", "partition", "original_filepath",
        "original_class_name", "multiclass_label_id", "binary_label_id", "similarity_group_id",
        "pipeline_id", "operation_id", "input_shape", "output_shape",
        "input_channels", "output_channels", "input_dtype", "output_dtype",
        "expected_output_range", "file_sha256", "pixel_sha256", "output_sha256", "validation_passed",
    ]
    _w_text("preprocessing_manifest.csv", _csv_str(man_hdrs, [[r[h] for h in man_hdrs] for r in manifest_rows]))
    _w_text("train_manifest.csv", _csv_str(man_hdrs, [[r[h] for h in man_hdrs] for r in train_rows]))
    _w_text("validation_manifest.csv", _csv_str(man_hdrs, [[r[h] for h in man_hdrs] for r in val_rows]))

    val_hdrs = [
        "original_sample_id", "original_image_id", "partition", "pipeline_id",
        "input_shape", "output_shape", "input_channels", "output_channels", "output_dtype",
        "min_value", "max_value", "mean_value", "std_value",
        "has_nan", "has_inf", "overflow", "underflow", "bounds_valid",
        "clipped_pixels", "clipped_ratio", "fallback_triggered",
        "inverse_mae", "inverse_max_abs_diff", "passed",
    ]
    _w_text(
        "numerical_validation.csv",
        _csv_str(val_hdrs, [[getattr(rec, h) for h in val_hdrs] for rec in validation_records]),
    )

    _w_json(
        "preprocessing_metadata.json",
        {
            "dataset_version": nrm_config.dataset_version,
            "split_version": nrm_config.split_version,
            "pipeline_id": entry.pipeline_id,
            "operation_ids": entry.ordered_operation_ids,
            "authorized_phase": "5.2",
            "authorized_partitions": summary_payload["authorized_partitions"],
            "train_processed_count": summary_payload["train_processed_count"],
            "validation_processed_count": summary_payload["validation_processed_count"],
            "total_authorized_processed": summary_payload["total_authorized_processed"],
            "test_images_accessed": 0,
            "pipeline_fingerprint": entry.pipeline_fingerprint,
            "preprocessing_fingerprint": preprocessing_fingerprint,
            "config_fingerprint": nrm_config.config_fingerprint,
        },
    )
    _w_json("normalization_summary.json", summary_payload)
    _w_json(
        "pipeline_config_snapshot.json",
        {
            "pipeline": asdict(entry),
            "numerical_conventions": {
                "output_dtype": nrm_config.output_dtype,
                "fixed_scale_divisor": nrm_config.fixed_scale_divisor,
                "epsilon": nrm_config.epsilon,
                "std_ddof": nrm_config.std_ddof,
                "percentile_low": nrm_config.percentile_low,
                "percentile_high": nrm_config.percentile_high,
                "quantile_interpolation": nrm_config.quantile_interpolation,
                "constant_image_policy": nrm_config.constant_image_policy,
            },
        },
    )
    _w_json("source_artifact_fingerprints.json", source_fingerprints)
    _w_json("fit_scope_validation.json", fit_scope_report)
    _w_json("test_access_validation.json", test_access_report)
    _w_text("preprocessing_fingerprint.sha256", f"{preprocessing_fingerprint}  preprocessing_manifest.csv\n")
    return written


def persist_normalization_comparison_artifacts(
    cmp_dir: Path,
    algo_rows: List[Dict[str, Any]],
    part_stats_rows: List[Dict[str, Any]],
    per_class_rows: List[Dict[str, Any]],
    fitted_param_rows: List[Dict[str, Any]],
    cv_stability_rows: List[Dict[str, Any]],
    info_pres_rows: List[Dict[str, Any]],
    clipping_rows: List[Dict[str, Any]],
    pipeline_results: List[NormalizationPipelineResult],
    visualizations: List[str],
) -> List[str]:
    """Persist all 8 Phase 5.2 comparison tables and report under normalization_comparison/."""
    cmp_dir = Path(cmp_dir).resolve()
    cmp_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    def _w_csv(fname: str, rows: List[Dict[str, Any]], fallback_headers: List[str]) -> None:
        hdrs = list(dict.fromkeys(k for row in rows for k in row)) if rows else fallback_headers
        p = cmp_dir / fname
        atomic_write_text(p, _csv_str(hdrs, [[r.get(h, "") for h in hdrs] for r in rows]))
        written.append(str(p))

    _w_csv("normalization_algorithm_comparison.csv", algo_rows, ["pipeline_id"])
    _w_csv("normalization_partition_statistics.csv", part_stats_rows, ["pipeline_id", "partition"])
    _w_csv("per_class_normalization_statistics.csv", per_class_rows, ["pipeline_id", "original_class_name"])
    _w_csv("fitted_parameter_comparison.csv", fitted_param_rows, ["pipeline_id", "fit_scope"])
    _w_csv("cv_parameter_stability.csv", cv_stability_rows, ["pipeline_id", "parameter_name"])
    _w_csv("normalization_information_preservation.csv", info_pres_rows, ["pipeline_id"])
    _w_csv("normalization_clipping_analysis.csv", clipping_rows, ["pipeline_id", "partition"])

    lines = [
        "# Phase 5.2 Independent Normalization & Standardization Comparison Report",
        "",
        "Notice: Descriptive preprocessing comparison only (no model training or predictive selection).",
        "",
        "## 1. Pipeline Execution & Statistics Overview",
        "",
        "| Pipeline | Requires Fit | Output Range | Train Mean | Train Std | Val Mean | Val Std | Clipped Px | Runtime (s) | Status |",
        "| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for res in pipeline_results:
        tr = res.train_stats
        va = res.validation_stats
        lines.append(
            f"| `{res.pipeline_id}` | `{res.requires_fitting}` | `{res.expected_output_range}` | "
            f"`{tr['mean']:.6f}` | `{tr['std']:.6f}` | `{va['mean']:.6f}` | `{va['std']:.6f}` | "
            f"`{res.clipped_pixels_total:,}` | `{res.runtime_seconds:.3f}` | `{res.status}` |"
        )
    lines.extend([
        "",
        "## 2. Training-Only Information Preservation Summary",
        "",
        "| Pipeline | Between-Img Std | Within-Img Std | Top-5% Bright IoU | Bot-5% Dark IoU | Pixel Pearson Corr |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in info_pres_rows:
        lines.append(
            f"| `{r['pipeline_id']}` | `{r['between_image_mean_std']:.6f}` | `{r['mean_within_image_std']:.6f}` | "
            f"`{r['bright_top5pct_jaccard_mean']:.6f}` | `{r['dark_bottom5pct_jaccard_mean']:.6f}` | "
            f"`{r['within_image_pixel_corr_mean']:.6f}` |"
        )
    lines.extend(["", f"Visualizations Generated (`{len(visualizations)}`): " + ", ".join(f"`{Path(v).name}`" for v in visualizations), ""])

    rep_p = cmp_dir / "Normalization_Comparison_Report.md"
    atomic_write_text(rep_p, "\n".join(lines))
    written.append(str(rep_p))
    return written
