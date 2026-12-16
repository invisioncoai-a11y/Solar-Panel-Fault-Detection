"""End-to-end orchestration service and console formatter for Phase 4.6 Near-Duplicate Detection."""

from dataclasses import asdict
from pathlib import Path
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional

from Contracts.dataset_contracts import (
    DatasetAcquisitionConfig,
    DatasetAcquisitionResult,
    DatasetInspectionConfig,
    GroupConsistencyReport,
    NearDuplicateAuditResult,
    NearDuplicateDetectionConfig,
    SimilarityConflictRecord,
    SimilarityGraphEdge,
    SimilarityVerificationResult,
    ThresholdSensitivityResult,
    TransformationSimilarityRecord,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.candidate_pair_discovery import (
    discover_candidate_pairs,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.connected_component_grouper import (
    GroupingBundle,
    build_connected_component_groups,
    detect_excluded_sample_bridges,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.group_consistency_validator import (
    validate_group_consistency,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.native_image_cache import (
    build_native_image_cache,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.near_duplicate_reporter import (
    persist_near_duplicate_artifacts,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.perceptual_hash_metrics import (
    precompute_perceptual_hash_table,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.resolution_manifest_validator import (
    validate_and_load_resolution_state,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_config_validator import (
    validate_similarity_runtime_config,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_conflict_analyzer import (
    analyze_similarity_conflicts,
    build_similarity_conflict_markdown,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_graph_builder import (
    build_similarity_graph_edges,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_pair_verifier import (
    summarize_tier_counts,
    verify_candidate_pairs,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.threshold_sensitivity_analyzer import (
    run_threshold_sensitivity_and_policy_comparison,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.transformation_similarity_analyzer import (
    run_transformation_similarity_audit,
)
from Utilities.hashing import compute_canonical_json_sha256
from Visualization.visualization_core import VisualizationCore


def _build_markdown_narratives(
    near_config: NearDuplicateDetectionConfig,
    search_report: Dict[str, Any],
    tier_counts_elig: Dict[str, int],
    verifications_elig: List[SimilarityVerificationResult],
    conflicts: List[SimilarityConflictRecord],
    transformations: List[TransformationSimilarityRecord],
    primary_bundle: GroupingBundle,
    bridge_rows: List[Dict[str, Any]],
    policy_comparison_rows: List[ThresholdSensitivityResult],
) -> tuple[str, str, str]:
    non_sing = [g for g in primary_bundle.groups if not g.is_singleton]
    largest = max((g.member_count for g in primary_bundle.groups), default=0)
    mixed_grps = sum(1 for g in non_sing if g.is_mixed_class)
    critical_bridges = sum(1 for r in bridge_rows if bool(r["bridges_distinct_eligible_groups"]))

    cross_bin_elig = sum(1 for v in verifications_elig if v.pair.is_cross_binary)
    cross_cls_elig = sum(1 for v in verifications_elig if v.pair.is_cross_class)

    leakage_md = "\n".join([
        "# Near-Duplicate Pre-Split Leakage Risk Assessment",
        "",
        "## 1. Search Scope and Completeness",
        "",
        f"- **Search Method:** `{search_report['search_method']}` (Exhaustive: `{search_report['exhaustive']}`)",
        f"- **Original Population (`20,000`):** `{search_report['possible_unordered_pairs_original']:,}` possible pairs; "
        f"`{search_report['discovered_non_exact_original']:,}` non-exact candidates at `RMSE <= {near_config.max_rmse_threshold}` "
        f"(after excluding `{search_report['exact_duplicates_skipped']}` exact duplicate pairs already resolved in Phase 4.5).",
        f"- **Eligible Population (`19,972`):** `{search_report['possible_unordered_pairs_eligible']:,}` possible pairs; "
        f"`{search_report['discovered_non_exact_eligible']:,}` non-exact candidates.",
        "",
        "## 2. Similarity Confidence Stratification (Eligible Population)",
        "",
        f"- **Tier 1 (`High-Confidence Near-Identity`):** `{tier_counts_elig['TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY']}` pairs",
        f"- **Tier 2 (`Probable Similarity`):** `{tier_counts_elig['TIER_2_PROBABLE_SIMILARITY']}` pairs",
        f"- **Tier 3 (`Ambiguous Similarity`):** `{tier_counts_elig['TIER_3_AMBIGUOUS_SIMILARITY']}` pairs",
        f"- **Cross-Class Pairs (Eligible):** `{cross_cls_elig}` (including `{cross_bin_elig}` Normal-vs-Anomaly conflicts)",
        "",
        "## 3. Graph Grouping & Bridge Leakage Findings",
        "",
        f"- **Primary Policy (`{near_config.primary_grouping_policy_name}`):** `{len(primary_bundle.groups)}` total groups "
        f"(`{len(non_sing)}` non-singleton components, largest size `{largest}`, `{mixed_grps}` mixed-label components).",
        f"- **Excluded-Sample Bridges:** `{len(bridge_rows)}` excluded-to-eligible attachments checked; "
        f"`{critical_bridges}` excluded samples bridge distinct eligible groups.",
        f"- **Transformation-Aware Audit (Isolated):** `{len(transformations)}` candidate matches observed under geometric/offset transforms (not auto-merged).",
        "- **Boundary Disclaimer:** Visual similarity grouping enforces image-content disjointness across future splits only; "
        "absent physical farm/flight/module metadata cannot certify site-level disjointness.",
        "",
    ])

    pol_lines = [
        "# Recommended Conservative Similarity-Aware Grouping Policy",
        "",
        "## 1. Policy Comparison Summary (Eligible Population `19,972`)",
        "",
        "| Policy | Family | Accepted Edges | Groups | Non-Singleton | Largest | Mixed-Class Groups | Chaining Excess |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in policy_comparison_rows:
        pol_lines.append(
            f"| `{r.policy_name}` | {r.policy_family} | {r.accepted_edge_count} | "
            f"{r.similarity_group_count} | {r.non_singleton_group_count} | {r.largest_group_size} | "
            f"{r.mixed_class_group_count} | {r.chaining_excess_pairs} |"
        )
    pol_lines.extend([
        "",
        "## 2. Recommended Candidate Policy: `conservative_multisignal_v1`",
        "",
        f"- **Rule:** Non-exact pairs satisfying `RMSE <= {near_config.tier1_max_rmse}` AND "
        f"`SSIM >= {near_config.tier1_min_ssim}` AND (`min(aHash, dHash, pHash) <= {near_config.tier1_max_hash_dist}` OR `RMSE <= 1.2`).",
        "- **Scientific Rationale:** Eliminates the massive false-positive chaining of loose `RMSE <= 5.0` or unconstrained `RMSE <= 2.0` on smooth low-contrast `No-Anomaly` modules, while reliably capturing near-identical recompressions and cross-binary `Normal vs Anomaly` pairs so they can never span `train/val/test` splits.",
        "- **Status:** Candidate administrative grouping manifest pending researcher authorization before Phase 4.7 dataset materialization and Phase 4.8 splitting.",
        "",
    ])

    audit_md = "\n".join([
        "# Phase 4.6 Near-Duplicate Audit & Candidate Grouping Summary",
        "",
        f"- **Dataset Version:** `{near_config.expected_dataset_version}`",
        f"- **Original / Eligible Counts:** `{search_report['population_original_count']}` / `{search_report['population_eligible_count']}`",
        f"- **Exhaustive Search Method:** `{search_report['search_method']}` (`{search_report['runtime_seconds']}s`)",
        f"- **Candidates (Original / Eligible):** `{search_report['discovered_non_exact_original']}` / `{search_report['discovered_non_exact_eligible']}`",
        f"- **Primary Policy (`{near_config.primary_grouping_policy_name}`):** `{len(primary_bundle.groups)}` groups, `{len(non_sing)}` non-singletons, max size `{largest}`",
        "",
        leakage_md,
    ])
    return leakage_md, "\n".join(pol_lines), audit_md


class NearDuplicateAuditService:
    """Executes all 23 steps of Phase 4.6 Near-Duplicate Detection & Similarity Grouping."""

    def execute(
        self,
        acq_config: DatasetAcquisitionConfig,
        insp_config: DatasetInspectionConfig,
        near_config: NearDuplicateDetectionConfig,
        acq_result: DatasetAcquisitionResult,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> NearDuplicateAuditResult:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            errors: List[str] = []
            warnings: List[str] = list(acq_result.warnings)

            if not near_config.enabled:
                errors.append("Near-duplicate detection is disabled in configuration.")
                return self._failed(acq_config, near_config, errors, warnings, time.perf_counter() - t0)

            cfg_errs = validate_similarity_runtime_config(acq_config, near_config)
            if cfg_errs:
                errors.extend(cfg_errs)
                return self._failed(acq_config, near_config, errors, warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Validating Phases 4.1-4.5 manifests, fingerprints, and retention decisions...")

            res_bundle = validate_and_load_resolution_state(
                acq_config=acq_config,
                insp_config=insp_config,
                near_config=near_config,
                acq_result=acq_result,
            )
            warnings.extend(res_bundle.warnings)
            if not res_bundle.valid:
                errors.extend(res_bundle.errors)
                return self._failed(acq_config, near_config, errors, warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback(f"Caching {len(res_bundle.samples)} native (40x24) uint8 grayscale images...")

            img_cache = build_native_image_cache(samples=res_bundle.samples, acq_config=acq_config)
            if not img_cache.integrity_verified:
                errors.extend(img_cache.errors)
                return self._failed(acq_config, near_config, errors, warnings, time.perf_counter() - t0)

            if progress_callback:
                progress_callback("Running exhaustive blocked float64 candidate pair search...")

            disc = discover_candidate_pairs(
                images_u8=img_cache.images_u8,
                samples=res_bundle.samples,
                eligibility_by_sid=res_bundle.eligibility_by_sample_id,
                exact_pair_keys=res_bundle.exact_duplicate_pair_keys,
                max_rmse_threshold=near_config.max_rmse_threshold,
                block_size=near_config.block_size,
                search_method=near_config.search_method,
            )

            if progress_callback:
                progress_callback(
                    f"Precomputing 64-bit hashes and verifying {len(disc.pairs)} candidates across multi-signal metrics..."
                )

            hash_table = precompute_perceptual_hash_table(
                images_u8=img_cache.images_u8,
                hash_size=near_config.perceptual_hash_size,
            )
            verifications = verify_candidate_pairs(
                images_u8=img_cache.images_u8,
                pairs=disc.pairs,
                indices_a=disc.indices_a,
                indices_b=disc.indices_b,
                hash_table=hash_table,
                config=near_config,
            )
            verifications_elig = [v for v in verifications if v.pair.both_eligible]
            tier_counts_elig = summarize_tier_counts(verifications, eligible_only=True)
            tier_counts_orig = summarize_tier_counts(verifications, eligible_only=False)

            conflicts = analyze_similarity_conflicts(
                verifications=verifications,
                primary_policy_name=near_config.primary_grouping_policy_name,
            )
            conflict_md = build_similarity_conflict_markdown(
                conflicts=conflicts,
                verifications_eligible_count=len(verifications_elig),
            )

            transformations: List[TransformationSimilarityRecord] = []
            if near_config.enable_transformation_audit:
                if progress_callback:
                    progress_callback("Running isolated transformation-aware audit (flips, rot180, offset, 1px shift)...")
                transformations = run_transformation_similarity_audit(
                    images_u8=img_cache.images_u8,
                    samples=res_bundle.samples,
                    eligibility_by_sid=res_bundle.eligibility_by_sample_id,
                    native_idx_a=disc.indices_a,
                    native_idx_b=disc.indices_b,
                    transform_rmse_threshold=near_config.transform_rmse_threshold,
                    block_size=near_config.block_size,
                )

            orig_sids = [s.sample_id for s in res_bundle.samples]
            elig_sids = list(res_bundle.eligible_sample_ids)
            orig_set = set(orig_sids)
            elig_set = res_bundle.eligible_sample_set

            sensitivity_rows: List[ThresholdSensitivityResult] = []
            policy_comparison_rows: List[ThresholdSensitivityResult] = []
            if near_config.enable_threshold_sensitivity:
                if progress_callback:
                    progress_callback("Evaluating RMSE/SSIM/pHash threshold sensitivity and policy comparison...")
                sensitivity_rows, policy_comparison_rows = run_threshold_sensitivity_and_policy_comparison(
                    original_sample_ids=orig_sids,
                    eligible_sample_ids=elig_sids,
                    samples_by_id=res_bundle.samples_by_id,
                    verifications=verifications,
                    config=near_config,
                )

            if progress_callback:
                progress_callback("Constructing primary & alternative similarity graphs and connected components...")

            prim_policy = near_config.primary_grouping_policy_name
            primary_edges = build_similarity_graph_edges(
                verifications=verifications,
                allowed_sample_ids=elig_set,
                policy_name=prim_policy,
                config=near_config,
            )
            primary_bundle = build_connected_component_groups(
                sample_ids=elig_sids,
                samples_by_id=res_bundle.samples_by_id,
                edges=primary_edges,
                policy_name=prim_policy,
                grouping_policy_version=near_config.grouping_policy_version,
                manifest_fingerprint=res_bundle.manifest_fingerprint,
                cleaning_policy_fingerprint=res_bundle.cleaning_policy_fingerprint,
            )

            # Original-population graph under primary policy to detect excluded-sample bridges
            edges_orig_primary = build_similarity_graph_edges(
                verifications=verifications,
                allowed_sample_ids=orig_set,
                policy_name=prim_policy,
                config=near_config,
            )
            orig_bundle_primary = build_connected_component_groups(
                sample_ids=orig_sids,
                samples_by_id=res_bundle.samples_by_id,
                edges=edges_orig_primary,
                policy_name=prim_policy,
                grouping_policy_version=near_config.grouping_policy_version,
                manifest_fingerprint=res_bundle.manifest_fingerprint,
                cleaning_policy_fingerprint=res_bundle.cleaning_policy_fingerprint,
            )
            bridge_rows = detect_excluded_sample_bridges(
                original_groups=orig_bundle_primary.groups,
                eligible_bundle=primary_bundle,
                samples_by_id=res_bundle.samples_by_id,
                reason_by_sid=res_bundle.reason_by_sample_id,
                eligible_set=elig_set,
                edges_original=edges_orig_primary,
            )

            # Alternative grouping bundles saved into isolated subdirectories
            alt_bundles: Dict[str, tuple[List[SimilarityGraphEdge], GroupingBundle]] = {}
            for alt_name in ("strict_multisignal_v1", "balanced_ssim_rmse_v1", "rmse_le_2_0_only"):
                if alt_name == prim_policy:
                    continue
                alt_edges = build_similarity_graph_edges(
                    verifications=verifications,
                    allowed_sample_ids=elig_set,
                    policy_name=alt_name,
                    config=near_config,
                )
                alt_grp = build_connected_component_groups(
                    sample_ids=elig_sids,
                    samples_by_id=res_bundle.samples_by_id,
                    edges=alt_edges,
                    policy_name=alt_name,
                    grouping_policy_version=near_config.grouping_policy_version,
                    manifest_fingerprint=res_bundle.manifest_fingerprint,
                    cleaning_policy_fingerprint=res_bundle.cleaning_policy_fingerprint,
                )
                alt_bundles[alt_name] = (alt_edges, alt_grp)

            consistency = validate_group_consistency(
                project_root=Path(near_config.project_root).resolve(),
                policy_name=prim_policy,
                eligible_sample_ids=elig_sids,
                excluded_sample_ids=res_bundle.excluded_sample_ids,
                samples_by_id=res_bundle.samples_by_id,
                edges=primary_edges,
                groups=primary_bundle.groups,
                assignments=primary_bundle.assignments,
                conflicts=conflicts,
            )
            if not consistency.passed:
                errors.extend(consistency.violations)
                return self._failed(
                    acq_config, near_config, errors, warnings, time.perf_counter() - t0,
                    consistency=consistency,
                )

            grouping_fingerprint = compute_canonical_json_sha256({
                "policy_name": prim_policy,
                "grouping_policy_version": near_config.grouping_policy_version,
                "cleaning_policy_fingerprint": res_bundle.cleaning_policy_fingerprint,
                "assignments": [
                    [a.original_sample_id, a.similarity_group_id] for a in primary_bundle.assignments
                ],
            })
            near_audit_fingerprint = compute_canonical_json_sha256({
                "dataset_version": near_config.expected_dataset_version,
                "manifest_fingerprint": res_bundle.manifest_fingerprint,
                "exact_audit_fingerprint": res_bundle.exact_audit_fingerprint,
                "cleaning_policy_fingerprint": res_bundle.cleaning_policy_fingerprint,
                "config_fingerprint": near_config.config_fingerprint,
                "candidate_grouping_fingerprint": grouping_fingerprint,
                "evaluated_pairs_original": len(verifications),
                "evaluated_pairs_eligible": len(verifications_elig),
                "tier_counts_eligible": tier_counts_elig,
            })

            leakage_md, rec_pol_md, audit_md = _build_markdown_narratives(
                near_config=near_config,
                search_report=disc.report,
                tier_counts_elig=tier_counts_elig,
                verifications_elig=verifications_elig,
                conflicts=conflicts,
                transformations=transformations,
                primary_bundle=primary_bundle,
                bridge_rows=bridge_rows,
                policy_comparison_rows=policy_comparison_rows,
            )

            singletons_cnt = sum(1 for g in primary_bundle.groups if g.is_singleton)
            non_sing_cnt = len(primary_bundle.groups) - singletons_cnt
            largest_size = max((g.member_count for g in primary_bundle.groups), default=0)
            mixed_lbl_cnt = sum(1 for g in primary_bundle.groups if (not g.is_singleton and g.is_mixed_class))
            cross_cls_elig = sum(1 for v in verifications_elig if v.pair.is_cross_class)
            cross_bin_elig = sum(1 for v in verifications_elig if v.pair.is_cross_binary)
            bridge_detected = sum(1 for r in bridge_rows if bool(r["bridges_distinct_eligible_groups"]))

            viz_paths: List[str] = []
            if near_config.generate_visualizations:
                if progress_callback:
                    progress_callback("Generating 18 decoupled Phase 4.6 diagnostic visualizations...")
                viz_dir = Path(near_config.output_audit_dir).resolve() / "visualizations"
                ext_root = Path(acq_config.extracted_dataset_path).resolve()

                ver_dicts = [
                    {
                        "canonical_pair_id": v.pair.canonical_pair_id,
                        "image_id_a": v.pair.image_id_a,
                        "image_id_b": v.pair.image_id_b,
                        "filepath_a": v.pair.filepath_a,
                        "filepath_b": v.pair.filepath_b,
                        "class_name_a": v.pair.class_name_a,
                        "class_name_b": v.pair.class_name_b,
                        "binary_label_a": v.pair.binary_label_a,
                        "binary_label_b": v.pair.binary_label_b,
                        "both_eligible": v.pair.both_eligible,
                        "is_cross_class": v.pair.is_cross_class,
                        "is_cross_binary": v.pair.is_cross_binary,
                        "label_relationship": v.label_relationship,
                        "rmse": v.pixel_metrics.rmse,
                        "ssim": v.structural_metrics.ssim,
                        "dhash_hamming": v.hash_metrics.dhash_hamming,
                        "phash_hamming": v.hash_metrics.phash_hamming,
                        "min_hamming": v.hash_metrics.min_hamming,
                        "similarity_tier": v.similarity_tier,
                    }
                    for v in verifications
                ]
                grp_dicts = [
                    {
                        "similarity_group_id": g.similarity_group_id,
                        "member_count": g.member_count,
                        "is_singleton": g.is_singleton,
                        "accepted_edge_count": g.accepted_edge_count,
                        "graph_density": g.graph_density,
                        "graph_diameter": g.graph_diameter,
                        "bridge_edge_count": g.bridge_edge_count,
                        "chaining_risk_level": g.chaining_risk_level,
                        "original_image_ids": g.original_image_ids,
                        "original_class_labels": g.original_class_labels,
                        "filepaths": [res_bundle.samples_by_id[s].relative_image_path for s in g.sample_ids],
                        "is_mixed_class": g.is_mixed_class,
                    }
                    for g in primary_bundle.groups
                ]
                viz_core = VisualizationCore()
                viz_paths = viz_core.render_phase4_6_near_duplicate_visualizations(
                    out_dir=viz_dir,
                    extracted_root=ext_root,
                    rmse_thresholds=near_config.rmse_thresholds,
                    verification_rows=ver_dicts,
                    sensitivity_rows=[asdict(r) for r in sensitivity_rows],
                    policy_comparison_rows=[asdict(r) for r in policy_comparison_rows],
                    group_rows=grp_dicts,
                    chaining_rows=primary_bundle.chaining_rows,
                    minority_rows=primary_bundle.minority_impact_rows,
                    edge_rows=[asdict(e) for e in primary_edges],
                    dpi=int(near_config.visualization_settings.get("figure_dpi", 150)),
                    style=str(near_config.visualization_settings.get("figure_style", "seaborn-v0_8-whitegrid")),
                )

            summary_payload = {
                "dataset_name": acq_config.dataset_name,
                "dataset_version": near_config.expected_dataset_version,
                "grouping_policy_version": near_config.grouping_policy_version,
                "primary_policy_name": prim_policy,
                "original_manifest_fingerprint": res_bundle.manifest_fingerprint,
                "exact_duplicate_audit_fingerprint": res_bundle.exact_audit_fingerprint,
                "cleaning_policy_fingerprint": res_bundle.cleaning_policy_fingerprint,
                "near_duplicate_audit_fingerprint": near_audit_fingerprint,
                "candidate_grouping_fingerprint": grouping_fingerprint,
                "config_fingerprint": near_config.config_fingerprint,
                "original_samples": len(orig_sids),
                "eligible_samples": len(elig_sids),
                "excluded_samples": len(res_bundle.excluded_sample_ids),
                "native_cache_bytes": img_cache.memory_bytes,
                "native_cache_load_seconds": img_cache.load_seconds,
                "search_method": near_config.search_method,
                "search_exhaustive": bool(disc.report["exhaustive"]),
                "possible_pairs_original": int(disc.report["possible_unordered_pairs_original"]),
                "possible_pairs_eligible": int(disc.report["possible_unordered_pairs_eligible"]),
                "evaluated_candidate_pairs_original": len(verifications),
                "evaluated_candidate_pairs_eligible": len(verifications_elig),
                "tier_counts_original": tier_counts_orig,
                "tier_counts_eligible": tier_counts_elig,
                "cross_class_pairs_eligible": cross_cls_elig,
                "cross_binary_pairs_eligible": cross_bin_elig,
                "transformation_candidates_count": len(transformations),
                "total_groups_primary": len(primary_bundle.groups),
                "singleton_groups_primary": singletons_cnt,
                "non_singleton_groups_primary": non_sing_cnt,
                "largest_group_size_primary": largest_size,
                "mixed_label_groups_primary": mixed_lbl_cnt,
                "bridge_edges_detected": bridge_detected,
                "consistency_validation_passed": consistency.passed,
            }

            if progress_callback:
                progress_callback("Persisting 28 Phase 4.6 audit reports and candidate group manifests...")

            artifacts = persist_near_duplicate_artifacts(
                near_config=near_config,
                summary_payload=summary_payload,
                search_report=disc.report,
                verifications=verifications,
                transformations=transformations,
                conflicts=conflicts,
                sensitivity_rows=sensitivity_rows,
                policy_comparison_rows=policy_comparison_rows,
                primary_edges=primary_edges,
                primary_bundle=primary_bundle,
                alternative_bundles=alt_bundles,
                bridge_rows=bridge_rows,
                consistency_report=consistency,
                conflict_md=conflict_md,
                leakage_risk_md=leakage_md,
                recommended_policy_md=rec_pol_md,
                audit_report_md=audit_md,
                manifest_fingerprint=res_bundle.manifest_fingerprint,
                exact_audit_fingerprint=res_bundle.exact_audit_fingerprint,
                cleaning_policy_fingerprint=res_bundle.cleaning_policy_fingerprint,
                near_audit_fingerprint=near_audit_fingerprint,
                grouping_fingerprint=grouping_fingerprint,
                visualizations=viz_paths,
            )

            _, peak_bytes = tracemalloc.get_traced_memory()
            runtime_sec = round(time.perf_counter() - t0, 4)

            return NearDuplicateAuditResult(
                dataset_name=acq_config.dataset_name,
                dataset_version=near_config.expected_dataset_version,
                grouping_policy_version=near_config.grouping_policy_version,
                primary_policy_name=prim_policy,
                original_samples=len(orig_sids),
                eligible_samples=len(elig_sids),
                search_method=near_config.search_method,
                search_exhaustive=bool(disc.report["exhaustive"]),
                possible_pairs_original=int(disc.report["possible_unordered_pairs_original"]),
                possible_pairs_eligible=int(disc.report["possible_unordered_pairs_eligible"]),
                evaluated_candidate_pairs_original=len(verifications),
                evaluated_candidate_pairs_eligible=len(verifications_elig),
                tier_counts_eligible=tier_counts_elig,
                cross_class_pairs_eligible=cross_cls_elig,
                cross_binary_pairs_eligible=cross_bin_elig,
                transformation_candidates_count=len(transformations),
                total_groups_primary=len(primary_bundle.groups),
                singleton_groups_primary=singletons_cnt,
                non_singleton_groups_primary=non_sing_cnt,
                largest_group_size_primary=largest_size,
                mixed_label_groups_primary=mixed_lbl_cnt,
                bridge_edges_detected=bridge_detected,
                chaining_warnings=primary_bundle.chaining_warnings,
                consistency_validation=consistency,
                generated_visualizations=viz_paths,
                generated_artifacts=artifacts,
                output_dir=str(Path(near_config.output_audit_dir).resolve()),
                near_duplicate_audit_fingerprint=near_audit_fingerprint,
                candidate_grouping_fingerprint=grouping_fingerprint,
                config_fingerprint=near_config.config_fingerprint,
                runtime_seconds=runtime_sec,
                peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
                memory_measurement_method="tracemalloc.get_traced_memory",
                execution_device=near_config.execution_device,
                status="COMPLETED",
                errors=errors,
                warnings=warnings,
            )
        finally:
            tracemalloc.stop()

    def _failed(
        self,
        acq_config: DatasetAcquisitionConfig,
        near_config: NearDuplicateDetectionConfig,
        errors: List[str],
        warnings: List[str],
        runtime_sec: float,
        consistency: Optional[GroupConsistencyReport] = None,
    ) -> NearDuplicateAuditResult:
        _, peak_bytes = tracemalloc.get_traced_memory()
        if consistency is None:
            consistency = GroupConsistencyReport(
                near_config.primary_grouping_policy_name, 0, 0,
                False, False, False, False, False, False, False, False, False, False, False, False,
                False, errors,
            )
        return NearDuplicateAuditResult(
            dataset_name=acq_config.dataset_name,
            dataset_version=near_config.expected_dataset_version,
            grouping_policy_version=near_config.grouping_policy_version,
            primary_policy_name=near_config.primary_grouping_policy_name,
            original_samples=0,
            eligible_samples=0,
            search_method=near_config.search_method,
            search_exhaustive=False,
            possible_pairs_original=0,
            possible_pairs_eligible=0,
            evaluated_candidate_pairs_original=0,
            evaluated_candidate_pairs_eligible=0,
            tier_counts_eligible={},
            cross_class_pairs_eligible=0,
            cross_binary_pairs_eligible=0,
            transformation_candidates_count=0,
            total_groups_primary=0,
            singleton_groups_primary=0,
            non_singleton_groups_primary=0,
            largest_group_size_primary=0,
            mixed_label_groups_primary=0,
            bridge_edges_detected=0,
            chaining_warnings=[],
            consistency_validation=consistency,
            generated_visualizations=[],
            generated_artifacts=[],
            output_dir=str(Path(near_config.output_audit_dir).resolve()),
            near_duplicate_audit_fingerprint="",
            candidate_grouping_fingerprint="",
            config_fingerprint=near_config.config_fingerprint,
            runtime_seconds=round(runtime_sec, 4),
            peak_memory_mb=round(peak_bytes / (1024 * 1024), 4),
            memory_measurement_method="tracemalloc.get_traced_memory",
            execution_device=near_config.execution_device,
            status="FAILED",
            errors=errors,
            warnings=warnings,
        )


def format_near_duplicate_summary_console(result: NearDuplicateAuditResult) -> str:
    """Format detailed Phase 4.6 CLI execution report matching Section 28 specification."""
    lines = [
        f"Phase 4.6 Near-Duplicate Audit Status       : {result.status}",
        f"Dataset Version                             : {result.dataset_version}",
        f"Grouping Policy Version / Primary Policy    : {result.grouping_policy_version} / {result.primary_policy_name}",
        f"Original / Eligible Samples                 : {result.original_samples} / {result.eligible_samples}",
        f"Search Method (Exhaustive)                  : {result.search_method} (exhaustive={result.search_exhaustive})",
        f"Possible Pairs (Original / Eligible)        : {result.possible_pairs_original:,} / {result.possible_pairs_eligible:,}",
        f"Evaluated Non-Exact Pairs (Orig / Elig)     : {result.evaluated_candidate_pairs_original} / {result.evaluated_candidate_pairs_eligible}",
        f"Verified Tiers (Elig T1 / T2 / T3)          : "
        f"{result.tier_counts_eligible.get('TIER_1_HIGH_CONFIDENCE_NEAR_IDENTITY', 0)} / "
        f"{result.tier_counts_eligible.get('TIER_2_PROBABLE_SIMILARITY', 0)} / "
        f"{result.tier_counts_eligible.get('TIER_3_AMBIGUOUS_SIMILARITY', 0)}",
        f"Cross-Class / Cross-Binary Pairs (Elig)     : {result.cross_class_pairs_eligible} / {result.cross_binary_pairs_eligible}",
        f"Transformation Audit Matches (Isolated)     : {result.transformation_candidates_count}",
        f"Similarity Groups (Total / Singletons / >1) : {result.total_groups_primary} / {result.singleton_groups_primary} / {result.non_singleton_groups_primary}",
        f"Largest Group / Mixed-Label Groups          : {result.largest_group_size_primary} / {result.mixed_label_groups_primary}",
        f"Excluded-Sample Bridges Detected            : {result.bridge_edges_detected}",
        f"Group Consistency Validation Passed         : {result.consistency_validation.passed}",
        f"Audit / Grouping Fingerprints               : {result.near_duplicate_audit_fingerprint[:16]}... / {result.candidate_grouping_fingerprint[:16]}...",
        f"Output Directory                            : {result.output_dir}",
        f"Artifacts / Visualizations                  : {len(result.generated_artifacts)} artifacts, {len(result.generated_visualizations)} plots",
        f"Execution Device / Runtime / Peak Memory    : {result.execution_device} / {result.runtime_seconds:.4f}s / {result.peak_memory_mb:.4f} MB",
    ]
    if result.chaining_warnings:
        lines.append(f"Chaining Warnings ({len(result.chaining_warnings)}):")
        lines.extend(f"  - {w}" for w in result.chaining_warnings[:10])
    if result.errors:
        lines.append("Errors:")
        lines.extend(f"  - {e}" for e in result.errors)
    if result.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in result.warnings)
    return "\n".join(lines)
