"""Atomic persistence repository for all 28 Phase 4.6 audit & candidate grouping artifacts."""

import csv
from dataclasses import asdict
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from Contracts.dataset_contracts import (
    GroupConsistencyReport,
    NearDuplicateDetectionConfig,
    SimilarityConflictRecord,
    SimilarityGraphEdge,
    SimilarityVerificationResult,
    ThresholdSensitivityResult,
    TransformationSimilarityRecord,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.connected_component_grouper import (
    GroupingBundle,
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
    near_config: NearDuplicateDetectionConfig,
    manifest_fingerprint: str,
    cleaning_policy_fingerprint: str,
) -> None:
    """Prevent silent overwrite of incompatible Phase 4.6 audit/grouping artifacts."""
    existing_sum = out_dir / "near_duplicate_summary.json"
    if not existing_sum.is_file():
        return
    try:
        with existing_sum.open("r", encoding="utf-8") as handle:
            prev = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Existing Phase 4.6 summary '{existing_sum}' unreadable: {exc}") from exc

    mismatches: List[str] = []
    for key, old_v, new_v in (
        ("dataset_version", prev.get("dataset_version"), near_config.expected_dataset_version),
        ("grouping_policy_version", prev.get("grouping_policy_version"), near_config.grouping_policy_version),
        ("original_manifest_fingerprint", prev.get("original_manifest_fingerprint"), manifest_fingerprint),
        ("cleaning_policy_fingerprint", prev.get("cleaning_policy_fingerprint"), cleaning_policy_fingerprint),
    ):
        if old_v is not None and str(old_v) != str(new_v):
            mismatches.append(f"{key}: existing='{old_v}' vs current='{new_v}'")
    if mismatches:
        raise RuntimeError(
            f"Incompatible existing Phase 4.6 artifacts at '{out_dir}' ({'; '.join(mismatches)}). "
            "Refusing silent overwrite."
        )


def _pair_headers() -> List[str]:
    return [
        "canonical_pair_id", "sample_id_a", "sample_id_b", "image_id_a", "image_id_b",
        "filepath_a", "filepath_b", "class_name_a", "class_name_b",
        "multiclass_label_a", "multiclass_label_b", "binary_label_a", "binary_label_b",
        "eligibility_a", "eligibility_b", "both_eligible",
        "file_sha256_a", "file_sha256_b", "pixel_sha256_a", "pixel_sha256_b",
        "is_cross_class", "is_cross_binary", "label_relationship",
        "rmse", "mae", "max_abs_diff", "pixel_equality_ratio",
        "diff_le_1_ratio", "diff_le_2_ratio", "diff_le_5_ratio",
        "ssim", "ncc", "ssim_win_size", "ssim_data_range",
        "ahash_hamming", "dhash_hamming", "phash_hamming", "min_hamming",
        "similarity_tier", "verification_status",
    ]


def _verification_row(v: SimilarityVerificationResult) -> List[Any]:
    p = v.pair
    px = v.pixel_metrics
    st = v.structural_metrics
    hm = v.hash_metrics
    return [
        p.canonical_pair_id, p.sample_id_a, p.sample_id_b, p.image_id_a, p.image_id_b,
        p.filepath_a, p.filepath_b, p.class_name_a, p.class_name_b,
        p.multiclass_label_a, p.multiclass_label_b, p.binary_label_a, p.binary_label_b,
        p.eligibility_a, p.eligibility_b, p.both_eligible,
        p.file_sha256_a, p.file_sha256_b, p.pixel_sha256_a, p.pixel_sha256_b,
        p.is_cross_class, p.is_cross_binary, v.label_relationship,
        px.rmse, px.mae, px.max_abs_diff, px.pixel_equality_ratio,
        px.diff_le_1_ratio, px.diff_le_2_ratio, px.diff_le_5_ratio,
        st.ssim, st.ncc, st.win_size, st.data_range,
        hm.ahash_hamming, hm.dhash_hamming, hm.phash_hamming, hm.min_hamming,
        v.similarity_tier, v.verification_status,
    ]


def _sensitivity_headers() -> List[str]:
    return [
        "policy_name", "policy_family", "rule_description", "population",
        "candidate_pair_count", "accepted_edge_count", "rejected_candidate_count",
        "affected_images_count", "same_class_edges", "cross_class_same_binary_edges",
        "cross_binary_edges", "similarity_group_count", "singleton_group_count",
        "non_singleton_group_count", "largest_group_size", "mixed_class_group_count",
        "mixed_binary_group_count", "minority_classes_grouped_samples",
        "chaining_excess_pairs", "false_positive_risk_note",
        "false_negative_risk_note", "chaining_risk_note",
    ]


def _sensitivity_row(r: ThresholdSensitivityResult) -> List[Any]:
    return [
        r.policy_name, r.policy_family, r.rule_description, r.population,
        r.candidate_pair_count, r.accepted_edge_count, r.rejected_candidate_count,
        r.affected_images_count, r.same_class_edges, r.cross_class_same_binary_edges,
        r.cross_binary_edges, r.similarity_group_count, r.singleton_group_count,
        r.non_singleton_group_count, r.largest_group_size, r.mixed_class_group_count,
        r.mixed_binary_group_count, r.minority_classes_grouped_samples,
        r.chaining_excess_pairs, r.false_positive_risk_note,
        r.false_negative_risk_note, r.chaining_risk_note,
    ]


def persist_near_duplicate_artifacts(
    near_config: NearDuplicateDetectionConfig,
    summary_payload: Dict[str, Any],
    search_report: Dict[str, Any],
    verifications: List[SimilarityVerificationResult],
    transformations: List[TransformationSimilarityRecord],
    conflicts: List[SimilarityConflictRecord],
    sensitivity_rows: List[ThresholdSensitivityResult],
    policy_comparison_rows: List[ThresholdSensitivityResult],
    primary_edges: List[SimilarityGraphEdge],
    primary_bundle: GroupingBundle,
    alternative_bundles: Dict[str, tuple[List[SimilarityGraphEdge], GroupingBundle]],
    bridge_rows: List[Dict[str, Any]],
    consistency_report: GroupConsistencyReport,
    conflict_md: str,
    leakage_risk_md: str,
    recommended_policy_md: str,
    audit_report_md: str,
    manifest_fingerprint: str,
    exact_audit_fingerprint: str,
    cleaning_policy_fingerprint: str,
    near_audit_fingerprint: str,
    grouping_fingerprint: str,
    visualizations: List[str],
) -> List[str]:
    """Atomically write all 28 top-level Phase 4.6 artifacts and alternative policy subdirs."""
    out = Path(near_config.output_audit_dir).resolve()
    viz_dir = out / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    _check_existing_compatibility(
        out_dir=out,
        near_config=near_config,
        manifest_fingerprint=manifest_fingerprint,
        cleaning_policy_fingerprint=cleaning_policy_fingerprint,
    )

    written: List[str] = []

    def _w_csv(dest: Path, headers: List[str], rows: List[List[Any]]) -> None:
        atomic_write_text(dest, _csv_str(headers, rows))
        written.append(str(dest))

    def _w_json(dest: Path, payload: Any) -> None:
        atomic_write_json(dest, payload)
        written.append(str(dest))

    def _w_text(dest: Path, content: str) -> None:
        atomic_write_text(dest, content)
        written.append(str(dest))

    # 1. near_duplicate_summary.json
    _w_json(out / "near_duplicate_summary.json", summary_payload)
    # 2. candidate_search_report.json
    _w_json(out / "candidate_search_report.json", search_report)

    ph = _pair_headers()
    elig_vers = [v for v in verifications if v.pair.both_eligible]

    # 3. original_population_candidate_pairs.csv
    _w_csv(out / "original_population_candidate_pairs.csv", ph, [_verification_row(v) for v in verifications])
    # 4. eligible_population_candidate_pairs.csv
    _w_csv(out / "eligible_population_candidate_pairs.csv", ph, [_verification_row(v) for v in elig_vers])
    # 5. multi_signal_similarity_metrics.csv (all verified candidate metrics sorted by RMSE)
    _w_csv(out / "multi_signal_similarity_metrics.csv", ph, [_verification_row(v) for v in elig_vers])
    # 6. high_confidence_similarity_pairs.csv
    _w_csv(
        out / "high_confidence_similarity_pairs.csv",
        ph,
        [_verification_row(v) for v in elig_vers if v.similarity_tier == "TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY"],
    )
    # 7. probable_similarity_pairs.csv
    _w_csv(
        out / "probable_similarity_pairs.csv",
        ph,
        [_verification_row(v) for v in elig_vers if v.similarity_tier == "TIER_2_PROBABLE_SIMILARITY"],
    )
    # 8. ambiguous_similarity_pairs.csv
    _w_csv(
        out / "ambiguous_similarity_pairs.csv",
        ph,
        [_verification_row(v) for v in elig_vers if v.similarity_tier == "TIER_3_AMBIGUOUS_SIMILARITY"],
    )
    # 9. same_class_similarity_pairs.csv
    _w_csv(
        out / "same_class_similarity_pairs.csv",
        ph,
        [_verification_row(v) for v in elig_vers if v.label_relationship == "SAME_MULTICLASS"],
    )
    # 10. cross_class_similarity_pairs.csv
    _w_csv(
        out / "cross_class_similarity_pairs.csv",
        ph,
        [_verification_row(v) for v in elig_vers if v.label_relationship != "SAME_MULTICLASS"],
    )
    # 11. cross_binary_similarity_pairs.csv
    _w_csv(
        out / "cross_binary_similarity_pairs.csv",
        ph,
        [_verification_row(v) for v in elig_vers if v.pair.is_cross_binary],
    )

    # 12. transformation_similarity_candidates.csv
    _w_csv(
        out / "transformation_similarity_candidates.csv",
        [
            "canonical_pair_id", "transform_name", "sample_id_a", "sample_id_b",
            "image_id_a", "image_id_b", "class_name_a", "class_name_b",
            "binary_label_a", "binary_label_b", "both_eligible",
            "native_rmse", "transformed_rmse", "transformed_mae", "transformed_max_abs_diff",
            "min_component_std", "mean_intensity_offset", "audit_note",
        ],
        [
            [
                t.canonical_pair_id, t.transform_name, t.sample_id_a, t.sample_id_b,
                t.image_id_a, t.image_id_b, t.class_name_a, t.class_name_b,
                t.binary_label_a, t.binary_label_b, t.both_eligible,
                t.native_rmse, t.transformed_rmse, t.transformed_mae, t.transformed_max_abs_diff,
                t.min_component_std, t.mean_intensity_offset, t.audit_note,
            ]
            for t in transformations
        ],
    )

    sh = _sensitivity_headers()
    # 13. threshold_sensitivity_analysis.csv
    _w_csv(out / "threshold_sensitivity_analysis.csv", sh, [_sensitivity_row(r) for r in sensitivity_rows])
    # 14. similarity_policy_comparison.csv
    _w_csv(out / "similarity_policy_comparison.csv", sh, [_sensitivity_row(r) for r in policy_comparison_rows])

    edge_headers = [
        "edge_id", "policy_name", "canonical_pair_id", "sample_id_a", "sample_id_b",
        "image_id_a", "image_id_b", "rmse", "ssim", "min_hash_hamming",
        "similarity_tier", "is_cross_class", "is_cross_binary", "via_excluded_bridge",
    ]
    grp_headers = [
        "similarity_group_id", "policy_name", "member_count", "is_singleton",
        "accepted_edge_count", "graph_density", "graph_diameter", "bridge_edge_count",
        "chaining_risk_level", "max_pairwise_rmse", "min_pairwise_ssim",
        "sample_ids", "original_image_ids", "original_class_labels",
        "distinct_class_count", "distinct_binary_count", "is_mixed_class",
        "is_mixed_binary", "group_category", "confidence_classification",
    ]
    mem_headers = [
        "similarity_group_id", "policy_name", "group_size", "original_sample_id",
        "original_image_id", "original_class_name", "original_multiclass_label_id",
        "original_binary_label_id", "group_category",
    ]
    asgn_headers = [
        "original_sample_id", "original_image_id", "original_filepath",
        "original_class_name", "original_multiclass_label_id", "original_binary_label_id",
        "similarity_group_id", "group_size", "group_category",
        "grouping_policy_version", "source_manifest_fingerprint",
        "source_cleaning_policy_fingerprint", "grouping_confidence_classification",
    ]

    # 15. similarity_graph_edges.csv
    _w_csv(
        out / "similarity_graph_edges.csv",
        edge_headers,
        [
            [
                e.edge_id, e.policy_name, e.canonical_pair_id, e.sample_id_a, e.sample_id_b,
                e.image_id_a, e.image_id_b, e.rmse, e.ssim, e.min_hash_hamming,
                e.similarity_tier, e.is_cross_class, e.is_cross_binary, e.via_excluded_bridge,
            ]
            for e in primary_edges
        ],
    )
    # 16. candidate_similarity_groups.csv
    _w_csv(
        out / "candidate_similarity_groups.csv",
        grp_headers,
        [
            [
                g.similarity_group_id, g.policy_name, g.member_count, g.is_singleton,
                g.accepted_edge_count, g.graph_density, g.graph_diameter, g.bridge_edge_count,
                g.chaining_risk_level, g.max_pairwise_rmse, g.min_pairwise_ssim,
                ";".join(g.sample_ids), ";".join(g.original_image_ids), ";".join(g.original_class_labels),
                g.distinct_class_count, g.distinct_binary_count, g.is_mixed_class,
                g.is_mixed_binary, g.group_category, g.confidence_classification,
            ]
            for g in primary_bundle.groups
        ],
    )
    # 17. candidate_group_members.csv (non-singleton component members for fast inspection)
    non_sing_grps = [g for g in primary_bundle.groups if not g.is_singleton]
    by_gid_asgn = {}
    for a in primary_bundle.assignments:
        by_gid_asgn.setdefault(a.similarity_group_id, []).append(a)
    mem_rows = []
    for g in non_sing_grps:
        for a in by_gid_asgn.get(g.similarity_group_id, []):
            mem_rows.append([
                g.similarity_group_id, g.policy_name, g.member_count,
                a.original_sample_id, a.original_image_id, a.original_class_name,
                a.original_multiclass_label_id, a.original_binary_label_id, g.group_category,
            ])
    _w_csv(out / "candidate_group_members.csv", mem_headers, mem_rows)
    # 18. candidate_group_assignments.csv (all 19,972 eligible assignments)
    _w_csv(
        out / "candidate_group_assignments.csv",
        asgn_headers,
        [
            [
                a.original_sample_id, a.original_image_id, a.original_filepath,
                a.original_class_name, a.original_multiclass_label_id, a.original_binary_label_id,
                a.similarity_group_id, a.group_size, a.group_category,
                a.grouping_policy_version, a.source_manifest_fingerprint,
                a.source_cleaning_policy_fingerprint, a.grouping_confidence_classification,
            ]
            for a in primary_bundle.assignments
        ],
    )

    # 19. excluded_sample_bridge_analysis.csv
    bridge_headers = [
        "policy_name", "original_component_id", "original_component_size",
        "excluded_sample_id", "excluded_image_id", "excluded_class_name",
        "phase45_exclusion_reason", "connected_eligible_image_ids",
        "connected_eligible_group_ids", "bridges_distinct_eligible_groups",
        "re_admitted_to_eligible", "leakage_implication",
    ]
    _w_csv(
        out / "excluded_sample_bridge_analysis.csv",
        bridge_headers,
        [[r[h] for h in bridge_headers] for r in bridge_rows],
    )

    # 20. group_chaining_analysis.csv
    chain_headers = [
        "similarity_group_id", "policy_name", "member_count", "accepted_edge_count",
        "complete_graph_edges", "transitive_implied_missing_edges", "graph_density",
        "graph_diameter", "bridge_edge_count", "chaining_risk_level",
        "max_pairwise_rmse", "min_pairwise_ssim", "distinct_class_count",
        "is_mixed_binary", "class_composition", "member_image_ids",
    ]
    _w_csv(
        out / "group_chaining_analysis.csv",
        chain_headers,
        [[r[h] for h in chain_headers] for r in primary_bundle.chaining_rows],
    )

    # 21. minority_class_group_impact.csv
    min_headers = [
        "class_id", "original_class_name", "is_priority_minority",
        "eligible_sample_count", "singleton_samples", "grouped_samples",
        "distinct_similarity_groups", "largest_group_size",
        "largest_single_class_concentration_pct", "mixed_label_groups_containing_class",
        "effective_independent_group_reduction_pct", "splitting_implication",
    ]
    _w_csv(
        out / "minority_class_group_impact.csv",
        min_headers,
        [[r[h] for h in min_headers] for r in primary_bundle.minority_impact_rows],
    )

    # 22. group_consistency_validation.json
    _w_json(out / "group_consistency_validation.json", asdict(consistency_report))
    # 23. similarity_conflict_report.md
    _w_text(out / "similarity_conflict_report.md", conflict_md)
    # 24. near_duplicate_leakage_risk_report.md
    _w_text(out / "near_duplicate_leakage_risk_report.md", leakage_risk_md)
    # 25. recommended_grouping_policy.md
    _w_text(out / "recommended_grouping_policy.md", recommended_policy_md)
    # 26. near_duplicate_config_snapshot.json
    _w_json(
        out / "near_duplicate_config_snapshot.json",
        {
            "expected_dataset_version": near_config.expected_dataset_version,
            "population_mode": near_config.population_mode,
            "grouping_policy_version": near_config.grouping_policy_version,
            "primary_grouping_policy_name": near_config.primary_grouping_policy_name,
            "search_method": near_config.search_method,
            "block_size": near_config.block_size,
            "max_rmse_threshold": near_config.max_rmse_threshold,
            "tier1_rules": {
                "max_rmse": near_config.tier1_max_rmse,
                "min_ssim": near_config.tier1_min_ssim,
                "max_hash_dist": near_config.tier1_max_hash_dist,
            },
            "tier2_rules": {
                "max_rmse": near_config.tier2_max_rmse,
                "min_ssim": near_config.tier2_min_ssim,
                "max_hash_dist": near_config.tier2_max_hash_dist,
            },
            "original_manifest_fingerprint": manifest_fingerprint,
            "exact_duplicate_audit_fingerprint": exact_audit_fingerprint,
            "cleaning_policy_fingerprint": cleaning_policy_fingerprint,
            "near_duplicate_audit_fingerprint": near_audit_fingerprint,
            "candidate_grouping_fingerprint": grouping_fingerprint,
            "config_fingerprint": near_config.config_fingerprint,
            "visualizations_generated": [Path(v).name for v in visualizations],
        },
    )
    # 27. near_duplicate_audit_fingerprint.sha256
    _w_text(
        out / "near_duplicate_audit_fingerprint.sha256",
        f"{near_audit_fingerprint}  near_duplicate_summary.json\n",
    )
    # 28. Near_Duplicate_Audit_Report.md
    _w_text(out / "Near_Duplicate_Audit_Report.md", audit_report_md)

    # Alternative grouping policy subdirectories (isolated cleanly under alternative_policies/)
    alt_root = out / "alternative_policies"
    for alt_name, (alt_edges, alt_bundle) in sorted(alternative_bundles.items()):
        alt_dir = alt_root / alt_name
        alt_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            alt_dir / "similarity_graph_edges.csv",
            _csv_str(
                edge_headers,
                [
                    [
                        e.edge_id, e.policy_name, e.canonical_pair_id, e.sample_id_a, e.sample_id_b,
                        e.image_id_a, e.image_id_b, e.rmse, e.ssim, e.min_hash_hamming,
                        e.similarity_tier, e.is_cross_class, e.is_cross_binary, e.via_excluded_bridge,
                    ]
                    for e in alt_edges
                ],
            ),
        )
        atomic_write_text(
            alt_dir / "candidate_similarity_groups.csv",
            _csv_str(
                grp_headers,
                [
                    [
                        g.similarity_group_id, g.policy_name, g.member_count, g.is_singleton,
                        g.accepted_edge_count, g.graph_density, g.graph_diameter, g.bridge_edge_count,
                        g.chaining_risk_level, g.max_pairwise_rmse, g.min_pairwise_ssim,
                        ";".join(g.sample_ids), ";".join(g.original_image_ids), ";".join(g.original_class_labels),
                        g.distinct_class_count, g.distinct_binary_count, g.is_mixed_class,
                        g.is_mixed_binary, g.group_category, g.confidence_classification,
                    ]
                    for g in alt_bundle.groups
                ],
            ),
        )
        atomic_write_text(
            alt_dir / "candidate_group_assignments.csv",
            _csv_str(
                asgn_headers,
                [
                    [
                        a.original_sample_id, a.original_image_id, a.original_filepath,
                        a.original_class_name, a.original_multiclass_label_id, a.original_binary_label_id,
                        a.similarity_group_id, a.group_size, a.group_category,
                        a.grouping_policy_version, a.source_manifest_fingerprint,
                        a.source_cleaning_policy_fingerprint, a.grouping_confidence_classification,
                    ]
                    for a in alt_bundle.assignments
                ],
            ),
        )

    return written
