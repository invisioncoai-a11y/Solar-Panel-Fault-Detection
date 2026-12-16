"""Multi-signal candidate pair verifier assigning transparent similarity confidence tiers."""

from typing import Dict, List

import numpy as np

from Contracts.dataset_contracts import (
    NearDuplicateDetectionConfig,
    SimilarityCandidatePair,
    SimilarityVerificationResult,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.perceptual_hash_metrics import (
    PerceptualHashTable,
    compute_batch_hash_metrics,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.pixel_distance_metrics import (
    compute_batch_pixel_distances,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.structural_similarity_metrics import (
    compute_batch_structural_metrics,
)


def classify_similarity_tier(
    rmse: float,
    ssim: float,
    min_hamming: int,
    config: NearDuplicateDetectionConfig,
) -> str:
    """Classify a verified non-exact candidate pair into Tiers 1..4 deterministically."""
    if rmse <= config.tier1_max_rmse and ssim >= config.tier1_min_ssim and (
        min_hamming <= config.tier1_max_hash_dist or rmse <= 1.2
    ):
        return "TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY"
    if (
        rmse <= config.tier2_max_rmse
        and ssim >= config.tier2_min_ssim
        and min_hamming <= config.tier2_max_hash_dist
    ):
        return "TIER_2_PROBABLE_SIMILARITY"
    if rmse <= config.max_rmse_threshold:
        return "TIER_3_AMBIGUOUS_SIMILARITY"
    return "TIER_4_DISTINCT"


def verify_candidate_pairs(
    images_u8: np.ndarray,
    pairs: List[SimilarityCandidatePair],
    indices_a: np.ndarray,
    indices_b: np.ndarray,
    hash_table: PerceptualHashTable,
    config: NearDuplicateDetectionConfig,
) -> List[SimilarityVerificationResult]:
    """Compute RMSE/MAE/SSIM/NCC/aHash/dHash/pHash across all discovered candidate pairs."""
    if not pairs:
        return []

    pix_list = compute_batch_pixel_distances(images_u8, indices_a, indices_b)
    str_list = compute_batch_structural_metrics(
        images_u8,
        indices_a,
        indices_b,
        win_size=config.ssim_window_size,
        data_range=config.ssim_data_range,
    )
    h_list = compute_batch_hash_metrics(hash_table, indices_a, indices_b)

    results: List[SimilarityVerificationResult] = []
    for pair, pmet, smet, hmet in zip(pairs, pix_list, str_list, h_list):
        tier = classify_similarity_tier(
            rmse=pmet.rmse,
            ssim=smet.ssim,
            min_hamming=hmet.min_hamming,
            config=config,
        )
        if pair.is_cross_binary:
            lbl_rel = "CROSS_BINARY"
        elif pair.is_cross_class:
            lbl_rel = "CROSS_CLASS_SAME_BINARY"
        else:
            lbl_rel = "SAME_MULTICLASS"

        results.append(
            SimilarityVerificationResult(
                pair=pair,
                pixel_metrics=pmet,
                structural_metrics=smet,
                hash_metrics=hmet,
                similarity_tier=tier,
                verification_status="VERIFIED_MULTI_SIGNAL",
                label_relationship=lbl_rel,
            )
        )

    results.sort(key=lambda r: (r.pixel_metrics.rmse, r.pair.canonical_pair_id))
    return results


def summarize_tier_counts(
    verifications: List[SimilarityVerificationResult],
    eligible_only: bool = True,
) -> Dict[str, int]:
    """Summarize verified candidate pair counts across Tiers 1..3."""
    counts = {
        "TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY": 0,
        "TIER_2_PROBABLE_SIMILARITY": 0,
        "TIER_3_AMBIGUOUS_SIMILARITY": 0,
    }
    for v in verifications:
        if eligible_only and not v.pair.both_eligible:
            continue
        if v.similarity_tier in counts:
            counts[v.similarity_tier] += 1
    return counts
