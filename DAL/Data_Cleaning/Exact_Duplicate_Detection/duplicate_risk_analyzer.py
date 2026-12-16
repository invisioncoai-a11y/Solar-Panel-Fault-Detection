"""Descriptive dataset leakage and label-conflict risk assessment (pre-split)."""

from typing import List

from Contracts.dataset_contracts import (
    DuplicateDistributionSummary,
    DuplicateLabelConflict,
)


def build_duplicate_leakage_risk_markdown(
    dataset_version: str,
    summary: DuplicateDistributionSummary,
    multiclass_conflicts: List[DuplicateLabelConflict],
    binary_conflicts: List[DuplicateLabelConflict],
) -> str:
    """Produce a descriptive risk assessment distinguishing confirmed facts from future split risks."""
    lines = [
        f"# Exact Duplicate Leakage & Supervision Risk Report (`{dataset_version}`)",
        "",
        "## 1. Current Dataset Partition Status",
        "- **Confirmed Fact:** No train, validation, or test splits exist in Phase 4.4; **no train-test leakage has occurred yet**.",
        "- **Audit Role:** Document confirmed exact-duplicate relationships and conflicting annotations so downstream Phases `4.5–4.8` can eliminate future evaluation contamination.",
        "",
        "## 2. Confirmed Duplicate & Conflict Summary",
        f"- **Verified Exact Duplicate Groups:** `{summary.unified_exact_duplicate_group_count}` (`{summary.images_involved_in_duplicates}` images, `{summary.exact_duplicate_pairs_count}` exact pairs, `{summary.excess_duplicate_copies_count}` excess copies).",
        f"- **Category A (Same-Class Consistent):** `{summary.same_class_group_count}` groups — redundant identical samples.",
        f"- **Category B (Cross-Class, Same-Binary):** `{summary.cross_class_same_binary_group_count}` groups — conflicting 12-class supervision across identical images.",
        f"- **Category C (Cross-Class, Cross-Binary):** `{summary.cross_class_cross_binary_group_count}` groups — conflicting Normal vs. Anomaly and multiclass labels.",
        "",
        "## 3. Identified Downstream Risks If Left Unresolved",
        "1. **Train-Test Duplicate Leakage (Future Split Risk):** Naive random stratified splitting could place one member of an identical duplicate group in `Train` and its twin in `Val` or `Test`, inflating validation/test metrics via exact memorization.",
        "2. **Contradictory Multiclass Supervision:** Keeping Category B/C cross-class conflicts forces any deterministic classifier to predict two incompatible classes for the exact same pixel input tensor, creating an unsolvable Bayes error floor.",
        f"3. **Binary Supervision Impact:** Category C conflicts = `{len(binary_conflicts)}` groups (`0` implies binary Normal-vs-Anomaly labels remain consistent across all exact duplicate groups even where 12-class fault subtypes disagree).",
        "4. **Redundant Weighting Distortion:** Leaving multiple identical copies in `Train` up-weights those modules unfairly in loss calculation and `k-NN` distance voting.",
        "",
        "## 4. Scientific Governance Boundaries",
        "- **Unverified Semantic Ground Truth:** We report confirmed exact conflicts rather than guessing which human expert label is semantically true.",
        "- **Need for Near-Duplicate Audit (Phase 4.6):** Exact hash/byte checks do not catch slightly cropped, re-encoded, or shifted near-identical acquisitions; Phase 4.6 remains strictly necessary before final splitting (`4.8`).",
    ]
    return "\n".join(lines) + "\n"
