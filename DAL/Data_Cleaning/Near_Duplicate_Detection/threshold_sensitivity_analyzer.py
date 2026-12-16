"""Threshold sensitivity sweep and 3-family grouping policy comparator."""

from typing import Callable, Dict, List, Set

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    NearDuplicateDetectionConfig,
    SimilarityVerificationResult,
    ThresholdSensitivityResult,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.connected_component_grouper import (
    _UnionFind,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.similarity_graph_builder import (
    POLICY_DESCRIPTIONS,
    policy_accepts_verification,
)

_PRIORITY_MINORITY = frozenset({"Diode-Multi", "Soiling", "Hot-Spot-Multi", "Hot-Spot"})


def _evaluate_rule_on_population(
    policy_name: str,
    policy_family: str,
    rule_description: str,
    population_label: str,
    pop_sample_ids: List[str],
    pop_sample_set: Set[str],
    samples_by_id: Dict[str, DatasetSampleRecord],
    verifications_in_pop: List[SimilarityVerificationResult],
    predicate: Callable[[SimilarityVerificationResult], bool],
    fp_note: str,
    fn_note: str,
) -> ThresholdSensitivityResult:
    uf = _UnionFind(pop_sample_ids)
    accepted = 0
    same_cls = 0
    cross_cls_bin = 0
    cross_bin = 0
    affected: Set[str] = set()

    for v in verifications_in_pop:
        if not predicate(v):
            continue
        p = v.pair
        accepted += 1
        affected.add(p.sample_id_a)
        affected.add(p.sample_id_b)
        uf.union(p.sample_id_a, p.sample_id_b)
        if p.is_cross_binary:
            cross_bin += 1
        elif p.is_cross_class:
            cross_cls_bin += 1
        else:
            same_cls += 1

    comp_members: Dict[str, List[str]] = {}
    for sid in pop_sample_ids:
        comp_members.setdefault(uf.find(sid), []).append(sid)

    total_grps = len(comp_members)
    singletons = sum(1 for m in comp_members.values() if len(m) == 1)
    non_singletons = total_grps - singletons
    largest = max((len(m) for m in comp_members.values()), default=0)

    mixed_cls = 0
    mixed_bin = 0
    minority_grouped = 0
    implied_pairs = 0
    for mems in comp_members.values():
        k = len(mems)
        if k > 1:
            implied_pairs += k * (k - 1) // 2
            clss = {samples_by_id[s].original_class_name for s in mems}
            bins = {samples_by_id[s].binary_label_id for s in mems}
            if len(clss) > 1:
                mixed_cls += 1
            if len(bins) > 1:
                mixed_bin += 1
            minority_grouped += sum(1 for s in mems if samples_by_id[s].original_class_name in _PRIORITY_MINORITY)

    chaining_excess = max(0, implied_pairs - accepted)
    if largest <= 2:
        chain_note = "Zero transitive chaining (pairs/singletons only)."
    elif chaining_excess == 0:
        chain_note = f"Complete cliques only (largest={largest}); zero chaining excess."
    elif largest >= 20 or chaining_excess > 100:
        chain_note = f"SEVERE chaining risk: largest={largest}, {chaining_excess} transitive excess pairs."
    else:
        chain_note = f"Moderate bounded chaining: largest={largest}, {chaining_excess} excess implied pairs."

    return ThresholdSensitivityResult(
        policy_name=policy_name,
        policy_family=policy_family,
        rule_description=rule_description,
        population=population_label,
        candidate_pair_count=len(verifications_in_pop),
        accepted_edge_count=accepted,
        rejected_candidate_count=len(verifications_in_pop) - accepted,
        affected_images_count=len(affected),
        same_class_edges=same_cls,
        cross_class_same_binary_edges=cross_cls_bin,
        cross_binary_edges=cross_bin,
        similarity_group_count=total_grps,
        singleton_group_count=singletons,
        non_singleton_group_count=non_singletons,
        largest_group_size=largest,
        mixed_class_group_count=mixed_cls,
        mixed_binary_group_count=mixed_bin,
        minority_classes_grouped_samples=minority_grouped,
        chaining_excess_pairs=chaining_excess,
        false_positive_risk_note=fp_note,
        false_negative_risk_note=fn_note,
        chaining_risk_note=chain_note,
    )


def run_threshold_sensitivity_and_policy_comparison(
    original_sample_ids: List[str],
    eligible_sample_ids: List[str],
    samples_by_id: Dict[str, DatasetSampleRecord],
    verifications: List[SimilarityVerificationResult],
    config: NearDuplicateDetectionConfig,
) -> tuple[List[ThresholdSensitivityResult], List[ThresholdSensitivityResult]]:
    """Run full RMSE/SSIM/pHash threshold sweep and 3-family grouping policy comparison."""
    elig_set = set(eligible_sample_ids)
    orig_set = set(original_sample_ids)
    elig_vers = [v for v in verifications if v.pair.both_eligible]

    sensitivity_rows: List[ThresholdSensitivityResult] = []

    # 1. RMSE-only sweep across ALL configured thresholds on Eligible (and Original for Phase 1 comparison)
    for tau in config.rmse_thresholds:
        sensitivity_rows.append(
            _evaluate_rule_on_population(
                policy_name=f"rmse_le_{tau:.1f}",
                policy_family="1_RMSE_Only_Sweep",
                rule_description=f"RMSE <= {tau:.1f}",
                population_label="Eligible_19972",
                pop_sample_ids=eligible_sample_ids,
                pop_sample_set=elig_set,
                samples_by_id=samples_by_id,
                verifications_in_pop=elig_vers,
                predicate=lambda v, t=tau: v.pixel_metrics.rmse <= t,
                fp_note="High FP risk above 2.0 on low-contrast No-Anomaly panels" if tau >= 2.0 else "Low-moderate FP risk",
                fn_note="May miss mild JPEG recompression above threshold" if tau <= 1.5 else "Low FN risk",
            )
        )
        sensitivity_rows.append(
            _evaluate_rule_on_population(
                policy_name=f"rmse_le_{tau:.1f}_orig",
                policy_family="1_RMSE_Only_Sweep_OriginalPop",
                rule_description=f"RMSE <= {tau:.1f} (Original 20k, non-exact)",
                population_label="Original_20000",
                pop_sample_ids=original_sample_ids,
                pop_sample_set=orig_set,
                samples_by_id=samples_by_id,
                verifications_in_pop=verifications,
                predicate=lambda v, t=tau: v.pixel_metrics.rmse <= t,
                fp_note="Includes pairs connected via Phase 4.5 excluded samples",
                fn_note="Reference reproduction baseline against Phase 1",
            )
        )

    # 2. SSIM thresholds paired with max_rmse <= 5.0 and tightened <= 2.5
    for s_tau in config.ssim_thresholds:
        sensitivity_rows.append(
            _evaluate_rule_on_population(
                policy_name=f"ssim_ge_{s_tau:.3f}_within_rmse5",
                policy_family="2_SSIM_Threshold_Sweep",
                rule_description=f"RMSE <= {config.max_rmse_threshold:.1f} AND SSIM >= {s_tau:.3f}",
                population_label="Eligible_19972",
                pop_sample_ids=eligible_sample_ids,
                pop_sample_set=elig_set,
                samples_by_id=samples_by_id,
                verifications_in_pop=elig_vers,
                predicate=lambda v, st=s_tau: v.structural_metrics.ssim >= st,
                fp_note="Uniform low-variance regions can still achieve high SSIM >= 0.99" if s_tau < 0.995 else "Minimal FP risk",
                fn_note="May reject slightly shifted JPEG blocks" if s_tau >= 0.995 else "Low FN risk",
            )
        )

    # 3. Perceptual hash Hamming distance thresholds paired with RMSE <= 2.0 & SSIM >= 0.98
    for h_tau in config.phash_thresholds:
        sensitivity_rows.append(
            _evaluate_rule_on_population(
                policy_name=f"rmse2_ssim98_minhash_le_{h_tau}",
                policy_family="3_PerceptualHash_Sweep",
                rule_description=f"RMSE <= 2.0 AND SSIM >= 0.98 AND min(aHash,dHash,pHash) <= {h_tau}",
                population_label="Eligible_19972",
                pop_sample_ids=eligible_sample_ids,
                pop_sample_set=elig_set,
                samples_by_id=samples_by_id,
                verifications_in_pop=elig_vers,
                predicate=lambda v, ht=h_tau: (
                    v.pixel_metrics.rmse <= 2.0
                    and v.structural_metrics.ssim >= 0.98
                    and v.hash_metrics.min_hamming <= ht
                ),
                fp_note="Blocks random flat-panel chance matches" if h_tau <= 2 else "Moderate flat-panel admission",
                fn_note="Very tight structural constraint" if h_tau <= 1 else "Balanced FN control",
            )
        )

    # 4. Canonical Policy Comparison (RMSE-only vs RMSE+SSIM vs Multi-Signal Conservative)
    policy_specs = [
        (
            "rmse_le_1_0_only",
            "RMSE-Only",
            "Minimal FP risk; misses slight JPEG recompressions (1.0 < RMSE <= 2.0)",
            "High FN risk for recompressed captures",
        ),
        (
            "rmse_le_2_0_only",
            "RMSE-Only",
            "Admits smooth flat gray panels with diverging local edges (dHash > 10)",
            "Low FN risk",
        ),
        (
            "rmse_le_5_0_only",
            "RMSE-Only",
            "Unacceptable FP inflation & giant chained uniform-panel components",
            "Negligible FN risk",
        ),
        (
            "balanced_ssim_rmse_v1",
            "RMSE+SSIM",
            "Admits very low-contrast No-Anomaly panels whose uniform blocks give high SSIM without perceptual hash match",
            "Low FN risk",
        ),
        (
            "conservative_multisignal_v1",
            "Multi-Signal Conservative (Recommended)",
            "Multi-signal guard (RMSE + SSIM + hash/sub-1.2 guard) suppresses flat-panel coincidence",
            "Controlled FN risk; ambiguous pairs flagged cleanly as Tier 2",
        ),
        (
            "strict_multisignal_v1",
            "Multi-Signal Strict",
            "Ultra-low FP risk",
            "Higher FN risk for pairs in RMSE (1.5, 2.0]",
        ),
    ]
    policy_comparison_rows: List[ThresholdSensitivityResult] = []
    for pname, fam, fp_n, fn_n in policy_specs:
        row = _evaluate_rule_on_population(
            policy_name=pname,
            policy_family=fam,
            rule_description=POLICY_DESCRIPTIONS[pname],
            population_label="Eligible_19972",
            pop_sample_ids=eligible_sample_ids,
            pop_sample_set=elig_set,
            samples_by_id=samples_by_id,
            verifications_in_pop=elig_vers,
            predicate=lambda v, pn=pname: policy_accepts_verification(v, pn, config),
            fp_note=fp_n,
            fn_note=fn_n,
        )
        policy_comparison_rows.append(row)

    return sensitivity_rows, policy_comparison_rows
