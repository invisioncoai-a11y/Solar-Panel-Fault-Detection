"""Exhaustive label-independent candidate pair discovery with exact int64 verification."""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    SimilarityCandidatePair,
)


@dataclass(frozen=True)
class CandidateDiscoveryOutput:
    """Complete exhaustive candidate pair discovery payload across Original & Eligible sets."""

    pairs: List[SimilarityCandidatePair]
    indices_a: np.ndarray
    indices_b: np.ndarray
    report: Dict[str, Any]


def _make_pair_id(sample_id_a: str, sample_id_b: str) -> str:
    lo, hi = (sample_id_a, sample_id_b) if sample_id_a < sample_id_b else (sample_id_b, sample_id_a)
    return f"{lo}__{hi}"


def discover_candidate_pairs(
    images_u8: np.ndarray,
    samples: List[DatasetSampleRecord],
    eligibility_by_sid: Dict[str, str],
    exact_pair_keys: Set[Tuple[str, str]],
    max_rmse_threshold: float,
    block_size: int = 512,
    search_method: str = "exhaustive_blocked_float64_gemm",
) -> CandidateDiscoveryOutput:
    """Discover all non-exact unordered image pairs with native pixel RMSE <= max_rmse_threshold."""
    t0 = time.perf_counter()
    n = len(samples)
    if n != images_u8.shape[0]:
        raise ValueError(f"Sample count ({n}) != image cache count ({images_u8.shape[0]}).")

    d = int(images_u8.shape[1] * images_u8.shape[2])
    n_elig = sum(1 for s in samples if eligibility_by_sid.get(s.sample_id) == "RETAIN")
    possible_orig = n * (n - 1) // 2
    possible_elig = n_elig * (n_elig - 1) // 2

    if n < 2:
        return CandidateDiscoveryOutput(
            pairs=[],
            indices_a=np.empty(0, dtype=np.int64),
            indices_b=np.empty(0, dtype=np.int64),
            report={
                "search_method": search_method,
                "exhaustive": True,
                "population_original_count": n,
                "population_eligible_count": n_elig,
                "possible_unordered_pairs_original": possible_orig,
                "possible_unordered_pairs_eligible": possible_elig,
                "screened_raw_pairs": 0,
                "exact_duplicates_skipped": 0,
                "discovered_non_exact_original": 0,
                "discovered_non_exact_eligible": 0,
                "discovered_bridge_pairs": 0,
                "max_rmse_threshold": max_rmse_threshold,
                "block_size": block_size,
                "runtime_seconds": 0.0,
            },
        )

    # Exact float64 blocked GEMM over flattened [N, D] vectors
    x64 = images_u8.reshape(n, d).astype(np.float64)
    norms = np.sum(x64 * x64, axis=1)
    # Slight safety margin guarantees zero false negatives before exact int64 check
    sse_screen_limit = float(d) * ((max_rmse_threshold + 1e-4) ** 2)
    sse_exact_limit = int(np.floor(float(d) * (max_rmse_threshold ** 2) + 1e-9))

    screened_raw = 0
    exact_skipped = 0
    cand_a: List[int] = []
    cand_b: List[int] = []

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        blk_rows = end - start
        # Only upper-triangle columns starting from `start`
        sub_norms = norms[start:]
        d2 = norms[start:end, None] + sub_norms[None, :] - 2.0 * (x64[start:end] @ x64[start:].T)

        # Mask self-pairs and lower triangle inside leading (blk_rows x blk_rows) square
        tril_r, tril_c = np.tril_indices(blk_rows, k=0)
        d2[tril_r, tril_c] = np.inf

        hit_r, hit_c = np.where(d2 <= sse_screen_limit)
        if len(hit_r) == 0:
            continue

        screened_raw += len(hit_r)
        glob_i = start + hit_r
        glob_j = start + hit_c

        # Overflow-safe exact signed int64 SSE verification on screened hits only
        diff = (
            images_u8[glob_i].reshape(-1, d).astype(np.int64)
            - images_u8[glob_j].reshape(-1, d).astype(np.int64)
        )
        exact_sse = np.sum(diff * diff, axis=1)
        keep_mask = exact_sse <= sse_exact_limit

        for pos in np.where(keep_mask)[0]:
            ia = int(glob_i[pos])
            ib = int(glob_j[pos])
            sa = samples[ia]
            sb = samples[ib]

            key = (sa.sample_id, sb.sample_id) if sa.sample_id < sb.sample_id else (sb.sample_id, sa.sample_id)
            if (
                key in exact_pair_keys
                or sa.file_sha256 == sb.file_sha256
                or sa.pixel_sha256 == sb.pixel_sha256
            ):
                exact_skipped += 1
                continue

            cand_a.append(ia)
            cand_b.append(ib)

    pairs: List[SimilarityCandidatePair] = []
    elig_count = 0
    bridge_count = 0

    for ia, ib in zip(cand_a, cand_b):
        sa = samples[ia]
        sb = samples[ib]
        if int(sa.original_image_id) > int(sb.original_image_id):
            sa, sb = sb, sa

        el_a = eligibility_by_sid.get(sa.sample_id, "RETAIN")
        el_b = eligibility_by_sid.get(sb.sample_id, "RETAIN")
        both_elig = (el_a == "RETAIN") and (el_b == "RETAIN")
        if both_elig:
            elig_count += 1
        elif (el_a == "RETAIN") != (el_b == "RETAIN"):
            bridge_count += 1

        pairs.append(
            SimilarityCandidatePair(
                canonical_pair_id=_make_pair_id(sa.sample_id, sb.sample_id),
                sample_id_a=sa.sample_id,
                sample_id_b=sb.sample_id,
                image_id_a=sa.original_image_id,
                image_id_b=sb.original_image_id,
                filepath_a=sa.relative_image_path,
                filepath_b=sb.relative_image_path,
                class_name_a=sa.original_class_name,
                class_name_b=sb.original_class_name,
                multiclass_label_a=sa.multiclass_label_id,
                multiclass_label_b=sb.multiclass_label_id,
                binary_label_a=sa.binary_label_id,
                binary_label_b=sb.binary_label_id,
                eligibility_a=el_a,
                eligibility_b=el_b,
                both_eligible=both_elig,
                file_sha256_a=sa.file_sha256,
                file_sha256_b=sb.file_sha256,
                pixel_sha256_a=sa.pixel_sha256,
                pixel_sha256_b=sb.pixel_sha256,
                is_cross_class=(sa.original_class_name != sb.original_class_name),
                is_cross_binary=(sa.binary_label_id != sb.binary_label_id),
            )
        )

    elapsed = round(time.perf_counter() - t0, 4)
    return CandidateDiscoveryOutput(
        pairs=pairs,
        indices_a=np.asarray(cand_a, dtype=np.int64),
        indices_b=np.asarray(cand_b, dtype=np.int64),
        report={
            "search_method": search_method,
            "exhaustive": True,
            "population_original_count": n,
            "population_eligible_count": n_elig,
            "possible_unordered_pairs_original": possible_orig,
            "possible_unordered_pairs_eligible": possible_elig,
            "screened_raw_pairs": screened_raw,
            "exact_duplicates_skipped": exact_skipped,
            "discovered_non_exact_original": len(pairs),
            "discovered_non_exact_eligible": elig_count,
            "discovered_bridge_pairs": bridge_count,
            "max_rmse_threshold": max_rmse_threshold,
            "block_size": block_size,
            "runtime_seconds": elapsed,
        },
    )
