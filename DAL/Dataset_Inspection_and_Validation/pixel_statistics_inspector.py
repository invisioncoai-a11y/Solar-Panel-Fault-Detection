"""Inspection-only native pixel statistics calculator and global/per-class accumulators."""

from typing import Dict, List

import numpy as np

from Contracts.dataset_contracts import ImageStatisticsRecord
from DAL.Dataset_Loading.label_encoder import IMMUTABLE_CLASS_MAPPING


def compute_image_pixel_statistics(
    arr: np.ndarray,
    sample_id: str,
    original_image_id: str,
    original_class_name: str,
    binary_label_id: int,
    percentiles: List[int],
) -> ImageStatisticsRecord:
    """Compute numerically stabilized descriptive pixel statistics on a native uint8 array."""
    if arr is None or arr.size == 0:
        return ImageStatisticsRecord(
            sample_id=sample_id, original_image_id=original_image_id,
            original_class_name=original_class_name, binary_label_id=binary_label_id,
            min_intensity=0.0, max_intensity=0.0, mean_intensity=0.0, median_intensity=0.0,
            std_intensity=0.0, var_intensity=0.0, dynamic_range=0.0, iqr=0.0,
            percentiles={f"p{p}": 0.0 for p in percentiles}, mad=0.0,
            skewness=0.0, kurtosis=0.0, entropy_bits=0.0,
            michelson_contrast=0.0, rms_contrast=0.0, zero_proportion=0.0, max255_proportion=0.0,
        )

    flat = arr.ravel().astype(np.float64)
    n = flat.size
    min_val = float(flat.min())
    max_val = float(flat.max())
    mean_val = float(flat.mean())
    var_val = float(flat.var(ddof=0))
    std_val = float(np.sqrt(max(0.0, var_val)))
    dyn_range = max_val - min_val

    pct_vals = np.percentile(flat, percentiles) if percentiles else np.array([], dtype=np.float64)
    pct_dict = {f"p{p}": round(float(v), 6) for p, v in zip(percentiles, pct_vals)}
    median_val = float(np.median(flat))
    q25, q75 = float(np.percentile(flat, 25)), float(np.percentile(flat, 75))
    iqr_val = q75 - q25
    mad_val = float(np.median(np.abs(flat - median_val)))

    if var_val <= 1e-12:
        skew_val = 0.0
        kurt_val = 0.0
    else:
        centered = flat - mean_val
        skew_val = float(np.mean(centered ** 3) / (std_val ** 3))
        kurt_val = float(np.mean(centered ** 4) / (var_val ** 2) - 3.0)

    counts = np.bincount(arr.ravel().astype(np.uint8), minlength=256)
    probs = counts[counts > 0].astype(np.float64) / float(n)
    entropy_bits = float(-np.sum(probs * np.log2(probs))) if probs.size > 0 else 0.0

    denom_mich = max_val + min_val
    michelson = float(dyn_range / denom_mich) if denom_mich > 0.0 else 0.0
    rms_contrast = float(std_val / 255.0)
    zero_prop = float(counts[0] / float(n))
    max255_prop = float(counts[255] / float(n))

    return ImageStatisticsRecord(
        sample_id=sample_id,
        original_image_id=original_image_id,
        original_class_name=original_class_name,
        binary_label_id=binary_label_id,
        min_intensity=min_val,
        max_intensity=max_val,
        mean_intensity=round(mean_val, 6),
        median_intensity=round(median_val, 6),
        std_intensity=round(std_val, 6),
        var_intensity=round(var_val, 6),
        dynamic_range=dyn_range,
        iqr=round(iqr_val, 6),
        percentiles=pct_dict,
        mad=round(mad_val, 6),
        skewness=round(skew_val, 6),
        kurtosis=round(kurt_val, 6),
        entropy_bits=round(entropy_bits, 6),
        michelson_contrast=round(michelson, 6),
        rms_contrast=round(rms_contrast, 6),
        zero_proportion=round(zero_prop, 6),
        max255_proportion=round(max255_prop, 6),
    )


def summarize_histogram(hist_counts: np.ndarray, percentiles: List[int]) -> Dict[str, object]:
    """Compute exact pooled statistics from a 256-bin uint8 pixel histogram."""
    total_px = int(hist_counts.sum())
    if total_px == 0:
        return {"pixel_count": 0, "mean": 0.0, "std": 0.0, "entropy_bits": 0.0, "percentiles": {}}

    values = np.arange(256, dtype=np.float64)
    probs = hist_counts.astype(np.float64) / float(total_px)
    mean_val = float(np.sum(values * probs))
    var_val = float(np.sum(((values - mean_val) ** 2) * probs))
    std_val = float(np.sqrt(max(0.0, var_val)))
    nz_probs = probs[probs > 0.0]
    entropy_bits = float(-np.sum(nz_probs * np.log2(nz_probs)))
    skew_val = float(np.sum(((values - mean_val) ** 3) * probs) / (std_val ** 3)) if var_val > 1e-12 else 0.0
    kurt_val = float(np.sum(((values - mean_val) ** 4) * probs) / (var_val ** 2) - 3.0) if var_val > 1e-12 else 0.0

    cdf = np.cumsum(hist_counts)
    nz_bins = np.where(hist_counts > 0)[0]
    min_val = int(nz_bins[0])
    max_val = int(nz_bins[-1])
    pct_out = {}
    for p in percentiles:
        target = (p / 100.0) * total_px
        idx = int(np.searchsorted(cdf, max(1.0, target), side="left"))
        pct_out[f"p{p}"] = min(255, max(0, idx))

    return {
        "pixel_count": total_px,
        "min": min_val,
        "max": max_val,
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "variance": round(var_val, 6),
        "skewness": round(skew_val, 6),
        "kurtosis": round(kurt_val, 6),
        "entropy_bits": round(entropy_bits, 6),
        "zero_proportion": round(float(hist_counts[0] / float(total_px)), 6),
        "max255_proportion": round(float(hist_counts[255] / float(total_px)), 6),
        "percentiles": pct_out,
    }


class PixelStatisticsAccumulator:
    """Streaming accumulator for exact dataset, Normal-vs-Anomaly, and per-class statistics."""

    def __init__(self, percentiles: List[int]) -> None:
        self.percentiles = percentiles
        self.global_hist = np.zeros(256, dtype=np.int64)
        self.binary_hist = {
            "Normal": np.zeros(256, dtype=np.int64),
            "Anomaly": np.zeros(256, dtype=np.int64),
        }
        self.class_hist: Dict[str, np.ndarray] = {
            c: np.zeros(256, dtype=np.int64) for c in IMMUTABLE_CLASS_MAPPING.keys()
        }
        self.per_image_records: List[ImageStatisticsRecord] = []

    def update(self, arr: np.ndarray, stat_rec: ImageStatisticsRecord) -> None:
        counts = np.bincount(arr.ravel().astype(np.uint8), minlength=256)
        self.global_hist += counts
        bin_key = "Normal" if stat_rec.binary_label_id == 0 else "Anomaly"
        self.binary_hist[bin_key] += counts
        if stat_rec.original_class_name in self.class_hist:
            self.class_hist[stat_rec.original_class_name] += counts
        self.per_image_records.append(stat_rec)

    @staticmethod
    def _summarize_image_distributions(recs: List[ImageStatisticsRecord]) -> Dict[str, object]:
        if not recs:
            return {"image_count": 0}
        means = np.array([r.mean_intensity for r in recs], dtype=np.float64)
        stds = np.array([r.std_intensity for r in recs], dtype=np.float64)
        ranges = np.array([r.dynamic_range for r in recs], dtype=np.float64)
        michs = np.array([r.michelson_contrast for r in recs], dtype=np.float64)
        ents = np.array([r.entropy_bits for r in recs], dtype=np.float64)
        return {
            "image_count": len(recs),
            "per_image_mean_avg": round(float(means.mean()), 6),
            "per_image_mean_std": round(float(means.std(ddof=0)), 6),
            "per_image_mean_min": round(float(means.min()), 6),
            "per_image_mean_max": round(float(means.max()), 6),
            "per_image_std_avg": round(float(stds.mean()), 6),
            "per_image_std_min": round(float(stds.min()), 6),
            "per_image_std_max": round(float(stds.max()), 6),
            "per_image_range_avg": round(float(ranges.mean()), 6),
            "per_image_michelson_avg": round(float(michs.mean()), 6),
            "per_image_entropy_avg": round(float(ents.mean()), 6),
        }

    def finalize(self) -> Dict[str, object]:
        per_class_rows: List[Dict[str, object]] = []
        by_class: Dict[str, List[ImageStatisticsRecord]] = {c: [] for c in IMMUTABLE_CLASS_MAPPING.keys()}
        for rec in self.per_image_records:
            by_class.setdefault(rec.original_class_name, []).append(rec)

        for cls_name in IMMUTABLE_CLASS_MAPPING.keys():
            pooled = summarize_histogram(self.class_hist[cls_name], self.percentiles)
            img_dist = self._summarize_image_distributions(by_class.get(cls_name, []))
            row: Dict[str, object] = {"original_class_name": cls_name}
            row.update({f"pooled_{k}": v for k, v in pooled.items() if k != "percentiles"})
            row["pooled_median"] = pooled["percentiles"].get("p50", 0)
            row.update(img_dist)
            per_class_rows.append(row)

        normal_recs = [r for r in self.per_image_records if r.binary_label_id == 0]
        anomaly_recs = [r for r in self.per_image_records if r.binary_label_id == 1]
        return {
            "non_radiometric_note": "Grayscale intensities [0, 255] are relative non-radiometric values, NOT Celsius.",
            "pooled_dataset_pixels": summarize_histogram(self.global_hist, self.percentiles),
            "global_histogram_256": self.global_hist.tolist(),
            "per_image_distributions": self._summarize_image_distributions(self.per_image_records),
            "normal_vs_anomaly": {
                "Normal": {
                    "pooled": summarize_histogram(self.binary_hist["Normal"], self.percentiles),
                    "per_image": self._summarize_image_distributions(normal_recs),
                },
                "Anomaly": {
                    "pooled": summarize_histogram(self.binary_hist["Anomaly"], self.percentiles),
                    "per_image": self._summarize_image_distributions(anomaly_recs),
                },
            },
            "per_class_statistics": per_class_rows,
        }
