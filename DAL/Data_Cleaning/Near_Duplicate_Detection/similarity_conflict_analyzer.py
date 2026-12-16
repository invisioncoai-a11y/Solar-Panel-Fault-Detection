"""Cross-class and cross-binary similarity conflict auditor (strictly non-excluding)."""

from typing import List

from Contracts.dataset_contracts import (
    SimilarityConflictRecord,
    SimilarityVerificationResult,
)


def analyze_similarity_conflicts(
    verifications: List[SimilarityVerificationResult],
    primary_policy_name: str,
) -> List[SimilarityConflictRecord]:
    """Extract all cross-class and cross-binary candidate pairs with preserved original labels."""
    conflicts: List[SimilarityConflictRecord] = []

    for ver in verifications:
        pair = ver.pair
        if not pair.is_cross_class and not pair.is_cross_binary:
            continue

        scope = "CROSS_BINARY" if pair.is_cross_binary else "CROSS_CLASS_SAME_BINARY"
        if ver.similarity_tier == "TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY":
            ambiguity = (
                "HIGH_CONFIDENCE_SUPERVISION_AMBIGUITY: Near-identical visual content carries "
                f"contradictory labels ('{pair.class_name_a}' vs '{pair.class_name_b}'). "
                "Do NOT auto-relabel or auto-exclude; retain and keep together inside one split group."
            )
            decision = f"GROUP_TOGETHER_{primary_policy_name.upper()}_KEEP_ORIGINAL_LABELS"
        elif ver.similarity_tier == "TIER_2_PROBABLE_SIMILARITY":
            ambiguity = (
                "MODERATE_AMBIGUITY: Visually related solar panels with distinct classes; "
                "subtle localized fault pixels may explain label difference."
            )
            decision = "RETAIN_DISTINCT_AUDIT_MONITORED"
        else:
            ambiguity = (
                "LOW_CONFIDENCE_HOMOGENEOUS_SIMILARITY: Low pixel RMSE on smooth or low-contrast modules; "
                "not treated as physical module identity."
            )
            decision = "RETAIN_DISTINCT_NO_GROUP_MERGE"

        conflicts.append(
            SimilarityConflictRecord(
                canonical_pair_id=pair.canonical_pair_id,
                sample_id_a=pair.sample_id_a,
                sample_id_b=pair.sample_id_b,
                image_id_a=pair.image_id_a,
                image_id_b=pair.image_id_b,
                original_class_a=pair.class_name_a,
                original_class_b=pair.class_name_b,
                binary_label_a=pair.binary_label_a,
                binary_label_b=pair.binary_label_b,
                both_eligible=pair.both_eligible,
                conflict_scope=scope,
                rmse=ver.pixel_metrics.rmse,
                ssim=ver.structural_metrics.ssim,
                mae=ver.pixel_metrics.mae,
                max_abs_diff=ver.pixel_metrics.max_abs_diff,
                ncc=ver.structural_metrics.ncc,
                ahash_hamming=ver.hash_metrics.ahash_hamming,
                dhash_hamming=ver.hash_metrics.dhash_hamming,
                phash_hamming=ver.hash_metrics.phash_hamming,
                similarity_tier=ver.similarity_tier,
                potential_supervision_ambiguity=ambiguity,
                proposed_grouping_decision=decision,
            )
        )

    conflicts.sort(key=lambda c: (0 if c.conflict_scope == "CROSS_BINARY" else 1, c.rmse, c.canonical_pair_id))
    return conflicts


def build_similarity_conflict_markdown(
    conflicts: List[SimilarityConflictRecord],
    verifications_eligible_count: int,
) -> str:
    """Build detailed Markdown audit of cross-class and cross-binary similarity findings."""
    cross_bin = [c for c in conflicts if c.conflict_scope == "CROSS_BINARY"]
    cross_cls_same_bin = [c for c in conflicts if c.conflict_scope == "CROSS_CLASS_SAME_BINARY"]
    tier1_cross_bin = [c for c in cross_bin if c.similarity_tier == "TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY"]
    elig_cross_bin = [c for c in cross_bin if c.both_eligible]

    lines = [
        "# Near-Duplicate Cross-Class and Cross-Binary Similarity Conflict Audit",
        "",
        "## 1. Executive Conflict Overview",
        "",
        f"- **Evaluated Non-Exact Eligible Pairs (`RMSE <= 5.0`):** `{verifications_eligible_count}`",
        f"- **Total Cross-Class Pairs (`All Populations`):** `{len(conflicts)}`",
        f"  - Cross-Class Same-Binary: `{len(cross_cls_same_bin)}`",
        f"  - Cross-Binary (`Normal` vs `Anomaly`): `{len(cross_bin)}` (`{len(elig_cross_bin)}` within Eligible Population)",
        f"  - Tier 1 High-Confidence Cross-Binary Conflicts: `{len(tier1_cross_bin)}`",
        "",
        "Unlike exact byte-identical duplicates (Phase 4.5), near-duplicate pairs can contain real faint hot-spots, "
        "hairline cracks, or single-pixel differences separating `No-Anomaly` from faulted panels. "
        "**Policy Rule:** Zero exclusions and zero relabeling are performed here.",
        "",
        "## 2. All Cross-Binary (`Normal` vs `Anomaly`) Pairs Sorted by RMSE (Top 40)",
        "",
        "| Pair ID | Img A (Class) | Img B (Class) | Eligible | RMSE | SSIM | dHash | pHash | Tier |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]

    for c in cross_bin[:40]:
        lines.append(
            f"| `{c.canonical_pair_id}` | `{c.image_id_a}` ({c.original_class_a}) | "
            f"`{c.image_id_b}` ({c.original_class_b}) | {c.both_eligible} | {c.rmse:.4f} | "
            f"{c.ssim:.4f} | {c.dhash_hamming} | {c.phash_hamming} | `{c.similarity_tier}` |"
        )

    lines.extend([
        "",
        "## 3. Cross-Class Same-Binary Pairs Sorted by RMSE (Top 40)",
        "",
        "| Pair ID | Img A (Class) | Img B (Class) | Eligible | RMSE | SSIM | dHash | Tier |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ])
    for c in cross_cls_same_bin[:40]:
        lines.append(
            f"| `{c.canonical_pair_id}` | `{c.image_id_a}` ({c.original_class_a}) | "
            f"`{c.image_id_b}` ({c.original_class_b}) | {c.both_eligible} | {c.rmse:.4f} | "
            f"{c.ssim:.4f} | {c.dhash_hamming} | `{c.similarity_tier}` |"
        )
    lines.append("")
    return "\n".join(lines)
