"""Deterministic similarity graph edge builder supporting multiple configurable policies."""

import hashlib
from typing import Dict, List, Set, Tuple

from Contracts.dataset_contracts import (
    NearDuplicateDetectionConfig,
    SimilarityGraphEdge,
    SimilarityVerificationResult,
)

POLICY_DESCRIPTIONS: Dict[str, str] = {
    "conservative_multisignal_v1": "Tier 1: RMSE <= tier1_max_rmse AND SSIM >= tier1_min_ssim AND (min_hash <= tier1_max_hash_dist OR RMSE <= 1.2)",
    "strict_multisignal_v1": "Strict Multi-Signal: RMSE <= 1.5 AND SSIM >= 0.99 AND min_hash <= 2",
    "balanced_ssim_rmse_v1": "RMSE + SSIM Dual Gate: RMSE <= 2.0 AND SSIM >= 0.98 (no perceptual hash gate)",
    "rmse_le_2_0_only": "RMSE-Only Baseline: RMSE <= 2.0 (single metric)",
    "rmse_le_1_0_only": "Strict RMSE-Only: RMSE <= 1.0",
    "rmse_le_5_0_only": "Loose RMSE-Only: RMSE <= 5.0",
}


def policy_accepts_verification(
    ver: SimilarityVerificationResult,
    policy_name: str,
    config: NearDuplicateDetectionConfig,
) -> bool:
    """Evaluate whether a verified similarity record satisfies `policy_name`."""
    rmse = ver.pixel_metrics.rmse
    ssim = ver.structural_metrics.ssim
    min_h = ver.hash_metrics.min_hamming

    if policy_name == "conservative_multisignal_v1":
        return (
            rmse <= config.tier1_max_rmse
            and ssim >= config.tier1_min_ssim
            and (min_h <= config.tier1_max_hash_dist or rmse <= 1.2)
        )
    if policy_name == "strict_multisignal_v1":
        return rmse <= 1.5 and ssim >= 0.99 and min_h <= 2
    if policy_name == "balanced_ssim_rmse_v1":
        return rmse <= 2.0 and ssim >= 0.98
    if policy_name == "rmse_le_2_0_only":
        return rmse <= 2.0
    if policy_name == "rmse_le_1_0_only":
        return rmse <= 1.0
    if policy_name == "rmse_le_5_0_only":
        return rmse <= 5.0
    raise ValueError(f"Unsupported similarity grouping policy '{policy_name}'.")


def _deterministic_edge_id(policy_name: str, canonical_pair_id: str) -> str:
    digest = hashlib.sha256(f"{policy_name}:{canonical_pair_id}".encode("utf-8")).hexdigest()[:12]
    return f"NDE_{digest}"


def build_similarity_graph_edges(
    verifications: List[SimilarityVerificationResult],
    allowed_sample_ids: Set[str],
    policy_name: str,
    config: NearDuplicateDetectionConfig,
) -> List[SimilarityGraphEdge]:
    """Build sorted, deduplicated, traceable undirected similarity graph edges over `allowed_sample_ids`."""
    seen_pairs: Set[Tuple[str, str]] = set()
    edges: List[SimilarityGraphEdge] = []

    for ver in verifications:
        pair = ver.pair
        if pair.sample_id_a == pair.sample_id_b:
            continue
        if pair.sample_id_a not in allowed_sample_ids or pair.sample_id_b not in allowed_sample_ids:
            continue
        if not ver.verification_status.startswith("VERIFIED"):
            continue
        if not policy_accepts_verification(ver, policy_name=policy_name, config=config):
            continue

        lo, hi = (
            (pair.sample_id_a, pair.sample_id_b)
            if pair.sample_id_a < pair.sample_id_b
            else (pair.sample_id_b, pair.sample_id_a)
        )
        if (lo, hi) in seen_pairs:
            continue
        seen_pairs.add((lo, hi))

        edges.append(
            SimilarityGraphEdge(
                edge_id=_deterministic_edge_id(policy_name, pair.canonical_pair_id),
                policy_name=policy_name,
                canonical_pair_id=pair.canonical_pair_id,
                sample_id_a=pair.sample_id_a,
                sample_id_b=pair.sample_id_b,
                image_id_a=pair.image_id_a,
                image_id_b=pair.image_id_b,
                rmse=ver.pixel_metrics.rmse,
                ssim=ver.structural_metrics.ssim,
                min_hash_hamming=ver.hash_metrics.min_hamming,
                similarity_tier=ver.similarity_tier,
                is_cross_class=pair.is_cross_class,
                is_cross_binary=pair.is_cross_binary,
                via_excluded_bridge=False,
            )
        )

    edges.sort(key=lambda e: (int(e.image_id_a), int(e.image_id_b), e.canonical_pair_id))
    return edges
