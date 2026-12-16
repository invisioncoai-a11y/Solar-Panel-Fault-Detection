"""Partition-streaming Phase 5.1 P0 baseline executor with online numerical & visual accumulators."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from Contracts.feature_contracts import (
    PartitionSampleRef,
    PreprocessingConfig,
    SampleNumericalValidationRecord,
)
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Preprocessing_Validation.input_validator import (
    validate_native_input,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.numerical_validator import (
    evaluate_numerical_preservation,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.output_validator import (
    validate_preprocessed_output,
)
from DAL.Data_Preprocessing.Preprocessing_Validation.pixel_preservation_validator import (
    verify_exact_pixel_preservation,
)
from DAL.Data_Preprocessing.Raw_Baseline.raw_baseline_pipeline import RawBaselinePipeline


def execute_contrast_partition(operation, pipeline_id, refs, raw_batch):
    """Execute one independent stateless operation; verify every array twice without writing images."""
    from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_validator import validate_contrast_sample
    from Utilities.hashing import compute_bytes_sha256
    outputs=np.empty(raw_batch.shape,dtype=np.float32);manifest=[];numerical=[]
    if len(refs)!=len(raw_batch): raise ValueError('Contrast input coverage mismatch.')
    for i,(ref,raw) in enumerate(zip(refs,raw_batch)):
        if ref.partition not in ('train','validation'): raise PermissionError('Test/unrecognized contrast partition.')
        original=raw.tobytes(order='C')
        if compute_bytes_sha256(original)!=ref.expected_pixel_sha256:
            raise RuntimeError('Contrast input identity differs from the verified source sample.')
        output=operation.transform(raw);repeated=operation.transform(raw)
        check=validate_contrast_sample(operation,raw,output,repeated,original)
        outputs[i]=output
        row={'original_sample_id':ref.original_sample_id,'original_image_id':ref.original_image_id,
             'partition':ref.partition,'original_filepath':ref.original_filepath,
             'original_class_name':ref.original_class_name,'multiclass_label_id':ref.multiclass_label_id,
             'binary_label_id':ref.binary_label_id,'similarity_group_id':ref.similarity_group_id,
             'pipeline_id':pipeline_id,'operation_id':operation.operation_id,
             'file_sha256':ref.expected_file_sha256,'pixel_sha256':ref.expected_pixel_sha256,
             'output_sha256':compute_bytes_sha256(output.astype('<f4',copy=False).tobytes(order='C')),
             'output_shape':'40x24','output_channels':1,'output_dtype':'float32','validation_passed':True}
        manifest.append(row)
        numerical.append({'original_sample_id':ref.original_sample_id,'partition':ref.partition,**check})
    return outputs,manifest,numerical


@dataclass
class PipelineExecutionStats:
    """Streaming execution summary, manifests, numerical records, and train-only plot samples."""

    manifest_rows: List[Dict[str, Any]]
    train_manifest_rows: List[Dict[str, Any]]
    validation_manifest_rows: List[Dict[str, Any]]
    numerical_records: List[SampleNumericalValidationRecord]
    train_processed_count: int
    validation_processed_count: int
    test_images_accessed: int
    input_shape_distribution: Dict[str, int]
    output_shape_distribution: Dict[str, int]
    input_channel_distribution: Dict[str, int]
    output_channel_distribution: Dict[str, int]
    max_observed_mae: float
    max_observed_rmse: float
    max_observed_abs_diff: float
    min_pixel_equality_ratio: float
    invalid_samples_count: int
    train_intensity_stats: Dict[str, float]
    validation_intensity_stats: Dict[str, float]
    train_histogram_256: List[int]
    representative_train_samples: Dict[str, Dict[str, Any]]


def execute_baseline_pipeline(
    pre_config: PreprocessingConfig,
    pipeline: RawBaselinePipeline,
    loader: PartitionAwareLoader,
    fit_guard: FitScopeGuard,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> PipelineExecutionStats:
    """Execute lossless P0 baseline strictly on authorized train and validation partitions."""
    cb = progress_callback or (lambda _m: None)
    manifest_rows: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    num_records: List[SampleNumericalValidationRecord] = []

    in_shapes: Dict[str, int] = {}
    out_shapes: Dict[str, int] = {}
    in_channels: Dict[str, int] = {}
    out_channels: Dict[str, int] = {}

    max_mae = 0.0
    max_rmse = 0.0
    max_abs = 0.0
    min_eq = 1.0
    invalid_cnt = 0

    train_hist = np.zeros(256, dtype=np.int64)
    reps: Dict[str, Dict[str, Any]] = {}

    part_accum: Dict[str, Dict[str, float]] = {
        "train": {"sum": 0.0, "sum_sq": 0.0, "pixels": 0.0, "min": 255.0, "max": 0.0},
        "validation": {"sum": 0.0, "sum_sq": 0.0, "pixels": 0.0, "min": 255.0, "max": 0.0},
    }

    for part in ("train", "validation"):
        fit_guard.assert_partition_transform_allowed(part, for_fitting=False)
        if part == "train" and not pre_config.train_partition_enabled:
            continue
        if part == "validation" and not pre_config.validation_partition_enabled:
            continue

        cb(f"Processing authorized '{part}' partition through P0 raw baseline...")
        for ref, raw_arr in loader.iter_partition_samples(part):
            in_val = validate_native_input(
                raw_arr,
                expected_height=pre_config.input_height,
                expected_width=pre_config.input_width,
                expected_channels=pre_config.input_channels,
                expected_dtype=pre_config.input_dtype,
            )
            if not in_val.valid:
                invalid_cnt += 1
                raise ValueError(f"Invalid native input {ref.original_sample_id}: {in_val.errors}")

            out_arr = pipeline.transform(raw_arr)
            out_val = validate_preprocessed_output(
                out_arr,
                expected_height=pre_config.input_height,
                expected_width=pre_config.input_width,
                expected_channels=pre_config.input_channels,
                expected_dtype=pre_config.output_dtype,
            )
            comp = evaluate_numerical_preservation(raw_arr, out_arr)
            exact_ok = verify_exact_pixel_preservation(raw_arr, out_arr)
            sample_ok = in_val.valid and out_val.valid and comp.passed and exact_ok
            if not sample_ok:
                invalid_cnt += 1

            s_in = f"{in_val.shape[0]}x{in_val.shape[1]}"
            s_out = f"{out_val.shape[0]}x{out_val.shape[1]}"
            in_shapes[s_in] = in_shapes.get(s_in, 0) + 1
            out_shapes[s_out] = out_shapes.get(s_out, 0) + 1
            c_in = str(in_val.channels)
            c_out = str(out_val.channels)
            in_channels[c_in] = in_channels.get(c_in, 0) + 1
            out_channels[c_out] = out_channels.get(c_out, 0) + 1

            max_mae = max(max_mae, comp.mae)
            max_rmse = max(max_rmse, comp.rmse)
            max_abs = max(max_abs, comp.max_abs_diff)
            min_eq = min(min_eq, comp.exact_pixel_equality_ratio)

            f64 = out_arr.astype(np.float64)
            acc = part_accum[part]
            acc["sum"] += float(np.sum(f64))
            acc["sum_sq"] += float(np.sum(f64 * f64))
            acc["pixels"] += float(f64.size)
            acc["min"] = min(acc["min"], float(np.min(f64)))
            acc["max"] = max(acc["max"], float(np.max(f64)))

            if part == "train":
                train_hist += np.bincount(raw_arr.ravel(), minlength=256)
                if ref.original_class_name not in reps:
                    reps[ref.original_class_name] = {
                        "original_sample_id": ref.original_sample_id,
                        "original_image_id": ref.original_image_id,
                        "class_name": ref.original_class_name,
                        "raw_uint8": raw_arr.copy(),
                        "baseline_out": out_arr.copy(),
                    }

            mrow = {
                "original_sample_id": ref.original_sample_id,
                "original_image_id": ref.original_image_id,
                "partition": part,
                "original_filepath": ref.original_filepath,
                "original_class_name": ref.original_class_name,
                "multiclass_label_id": ref.multiclass_label_id,
                "binary_label_id": ref.binary_label_id,
                "similarity_group_id": ref.similarity_group_id,
                "pipeline_id": pipeline.pipeline_id,
                "input_shape": s_in,
                "output_shape": s_out,
                "input_channels": in_val.channels,
                "output_channels": out_val.channels,
                "input_dtype": in_val.dtype,
                "output_dtype": out_val.dtype,
                "intensity_scale": "0_to_255",
                "file_sha256": ref.expected_file_sha256,
                "pixel_sha256": ref.expected_pixel_sha256,
                "validation_passed": sample_ok,
            }
            manifest_rows.append(mrow)
            if part == "train":
                train_rows.append(mrow)
            else:
                val_rows.append(mrow)

            num_records.append(
                SampleNumericalValidationRecord(
                    original_sample_id=ref.original_sample_id,
                    original_image_id=ref.original_image_id,
                    partition=part,
                    input_shape=s_in,
                    output_shape=s_out,
                    input_channels=in_val.channels,
                    output_channels=out_val.channels,
                    input_dtype=in_val.dtype,
                    output_dtype=out_val.dtype,
                    min_pixel_value=out_val.min_value,
                    max_pixel_value=out_val.max_value,
                    mae=comp.mae,
                    rmse=comp.rmse,
                    max_abs_diff=comp.max_abs_diff,
                    exact_pixel_equality_ratio=comp.exact_pixel_equality_ratio,
                    has_nan=comp.has_nan,
                    has_inf=comp.has_inf,
                    overflow=comp.overflow,
                    underflow=comp.underflow,
                    clipped=comp.clipped,
                    identity_preserved=True,
                    label_preserved=True,
                    passed=sample_ok,
                )
            )

    def _finalize_stats(acc: Dict[str, float]) -> Dict[str, float]:
        n_pix = acc["pixels"]
        if n_pix <= 0.0:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "total_pixels": 0}
        mean = acc["sum"] / n_pix
        var = max(0.0, (acc["sum_sq"] / n_pix) - (mean * mean))
        return {
            "mean": round(mean, 6),
            "std": round(float(np.sqrt(var)), 6),
            "min": round(acc["min"], 6),
            "max": round(acc["max"], 6),
            "total_pixels": int(n_pix),
        }

    return PipelineExecutionStats(
        manifest_rows=manifest_rows,
        train_manifest_rows=train_rows,
        validation_manifest_rows=val_rows,
        numerical_records=num_records,
        train_processed_count=len(train_rows),
        validation_processed_count=len(val_rows),
        test_images_accessed=0,
        input_shape_distribution=in_shapes,
        output_shape_distribution=out_shapes,
        input_channel_distribution=in_channels,
        output_channel_distribution=out_channels,
        max_observed_mae=max_mae,
        max_observed_rmse=max_rmse,
        max_observed_abs_diff=max_abs,
        min_pixel_equality_ratio=min_eq,
        invalid_samples_count=invalid_cnt,
        train_intensity_stats=_finalize_stats(part_accum["train"]),
        validation_intensity_stats=_finalize_stats(part_accum["validation"]),
        train_histogram_256=[int(x) for x in train_hist.tolist()],
        representative_train_samples=reps,
    )
