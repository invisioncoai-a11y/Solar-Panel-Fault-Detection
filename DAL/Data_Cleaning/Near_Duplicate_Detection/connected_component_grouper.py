"""Connected-component grouper, chaining analyzer, bridge detector, and minority-class impact evaluator."""

from collections import deque
from dataclasses import dataclass
import hashlib
from typing import Any, Dict, List, Set, Tuple

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    SimilarityGraphEdge,
    SimilarityGroup,
    SimilarityGroupAssignment,
)
from DAL.Dataset_Loading.label_encoder import ID_TO_CLASS_NAME, IMMUTABLE_CLASS_MAPPING


@dataclass(frozen=True)
class GroupingBundle:
    """Complete connected-component grouping outputs and diagnostic tables."""

    policy_name: str
    groups: List[SimilarityGroup]
    assignments: List[SimilarityGroupAssignment]
    chaining_rows: List[Dict[str, Any]]
    minority_impact_rows: List[Dict[str, Any]]
    chaining_warnings: List[str]


class _UnionFind:
    def __init__(self, items: List[str]) -> None:
        self.parent: Dict[str, str] = {x: x for x in items}
        self.rank: Dict[str, int] = {x: 0 for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _deterministic_group_id(policy_name: str, sorted_sample_ids: List[str]) -> str:
    payload = f"{policy_name}:{'|'.join(sorted_sample_ids)}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"NDG_{digest}"


def _compute_diameter_and_bridges(nodes: List[str], adj: Dict[str, List[str]]) -> Tuple[int, int]:
    """Compute exact unweighted BFS graph diameter and Tarjan bridge count on a component."""
    k = len(nodes)
    if k <= 1:
        return 0, 0
    if k == 2:
        return 1, 1 if adj.get(nodes[0]) else 0

    # BFS diameter (exact for small/medium components; bounded safety for very large > 400 components)
    diameter = 0
    bfs_sources = nodes if k <= 300 else nodes[:50]
    for src in bfs_sources:
        dist: Dict[str, int] = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            d_u = dist[u]
            if d_u > diameter:
                diameter = d_u
            for v in adj.get(u, ()):
                if v not in dist:
                    dist[v] = d_u + 1
                    q.append(v)

    # Iterative/recursive-safe Tarjan bridge count
    tin: Dict[str, int] = {}
    low: Dict[str, int] = {}
    timer = 0
    bridges = 0
    visited: Set[str] = set()

    for root in nodes:
        if root in visited:
            continue
        stack: List[Tuple[str, str, int]] = [(root, "", 0)]
        while stack:
            u, p, nbr_idx = stack[-1]
            if nbr_idx == 0:
                visited.add(u)
                tin[u] = low[u] = timer
                timer += 1
            nbrs = adj.get(u, ())
            if nbr_idx < len(nbrs):
                stack[-1] = (u, p, nbr_idx + 1)
                v = nbrs[nbr_idx]
                if v == p:
                    continue
                if v in visited:
                    if tin[v] < low[u]:
                        low[u] = tin[v]
                else:
                    stack.append((v, u, 0))
            else:
                stack.pop()
                if p:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > tin[p]:
                        bridges += 1
    return diameter, bridges


def build_connected_component_groups(
    sample_ids: List[str],
    samples_by_id: Dict[str, DatasetSampleRecord],
    edges: List[SimilarityGraphEdge],
    policy_name: str,
    grouping_policy_version: str,
    manifest_fingerprint: str,
    cleaning_policy_fingerprint: str,
) -> GroupingBundle:
    """Partition `sample_ids` into connected components and compute chaining & class impact."""
    ordered_ids = sorted(sample_ids, key=lambda sid: (int(samples_by_id[sid].original_image_id), sid))
    uf = _UnionFind(ordered_ids)

    edges_by_comp_raw: Dict[str, List[SimilarityGraphEdge]] = {}
    for edge in edges:
        if edge.sample_id_a in uf.parent and edge.sample_id_b in uf.parent:
            uf.union(edge.sample_id_a, edge.sample_id_b)

    members_by_root: Dict[str, List[str]] = {}
    for sid in ordered_ids:
        members_by_root.setdefault(uf.find(sid), []).append(sid)

    for edge in edges:
        if edge.sample_id_a in uf.parent:
            root = uf.find(edge.sample_id_a)
            edges_by_comp_raw.setdefault(root, []).append(edge)

    groups: List[SimilarityGroup] = []
    assignments: List[SimilarityGroupAssignment] = []
    chaining_rows: List[Dict[str, Any]] = []
    chaining_warnings: List[str] = []

    for root, comp_sids in members_by_root.items():
        # Deterministic ordering by numeric image ID
        comp_sids.sort(key=lambda sid: (int(samples_by_id[sid].original_image_id), sid))
        gid = _deterministic_group_id(policy_name, sorted(comp_sids))
        comp_edges = edges_by_comp_raw.get(root, [])
        k = len(comp_sids)
        e_cnt = len(comp_edges)

        adj: Dict[str, List[str]] = {sid: [] for sid in comp_sids}
        for edge in comp_edges:
            adj[edge.sample_id_a].append(edge.sample_id_b)
            adj[edge.sample_id_b].append(edge.sample_id_a)

        density = round((2.0 * e_cnt / (k * (k - 1))) if k > 1 else 1.0, 6)
        diameter, bridge_cnt = _compute_diameter_and_bridges(comp_sids, adj)

        if k == 1:
            chain_level = "NONE_SINGLETON"
        elif k == 2:
            chain_level = "NONE_PAIR"
        elif density >= 0.999999:
            chain_level = "LOW_COMPLETE_CLIQUE"
        elif diameter == 2 and bridge_cnt == 0:
            chain_level = "MODERATE_CONNECTED"
        else:
            chain_level = "HIGH_TRANSITIVE_CHAIN"
            chaining_warnings.append(
                f"Policy '{policy_name}' group {gid} exhibits transitive chaining "
                f"(size={k}, edges={e_cnt}, density={density:.3f}, diameter={diameter}, bridges={bridge_cnt})."
            )

        max_rmse = max((ed.rmse for ed in comp_edges), default=0.0)
        min_ssim = min((ed.ssim for ed in comp_edges), default=1.0)
        recs = [samples_by_id[sid] for sid in comp_sids]
        cls_labels = [r.original_class_name for r in recs]
        bin_labels = {r.binary_label_id for r in recs}
        distinct_cls = len(set(cls_labels))
        distinct_bin = len(bin_labels)
        is_mixed_cls = distinct_cls > 1
        is_mixed_bin = distinct_bin > 1

        if k == 1:
            gcat = "SINGLETON"
            conf = "DISTINCT_SINGLETON"
        elif is_mixed_bin:
            gcat = "MIXED_BINARY_COMPONENT"
            conf = f"{policy_name.upper()}_CROSS_BINARY"
        elif is_mixed_cls:
            gcat = "MIXED_MULTICLASS_COMPONENT"
            conf = f"{policy_name.upper()}_CROSS_CLASS"
        else:
            gcat = "HOMOGENEOUS_MULTI_MEMBER"
            conf = f"{policy_name.upper()}_SAME_CLASS"

        grp = SimilarityGroup(
            similarity_group_id=gid,
            policy_name=policy_name,
            member_count=k,
            is_singleton=(k == 1),
            accepted_edge_count=e_cnt,
            graph_density=density,
            graph_diameter=diameter,
            bridge_edge_count=bridge_cnt,
            chaining_risk_level=chain_level,
            max_pairwise_rmse=round(max_rmse, 6),
            min_pairwise_ssim=round(min_ssim, 6),
            sample_ids=comp_sids,
            original_image_ids=[r.original_image_id for r in recs],
            original_class_labels=cls_labels,
            distinct_class_count=distinct_cls,
            distinct_binary_count=distinct_bin,
            is_mixed_class=is_mixed_cls,
            is_mixed_binary=is_mixed_bin,
            group_category=gcat,
            confidence_classification=conf,
        )
        groups.append(grp)

        for rec in recs:
            assignments.append(
                SimilarityGroupAssignment(
                    original_sample_id=rec.sample_id,
                    original_image_id=rec.original_image_id,
                    original_filepath=rec.relative_image_path,
                    original_class_name=rec.original_class_name,
                    original_multiclass_label_id=rec.multiclass_label_id,
                    original_binary_label_id=rec.binary_label_id,
                    similarity_group_id=gid,
                    group_size=k,
                    group_category=gcat,
                    grouping_policy_version=grouping_policy_version,
                    source_manifest_fingerprint=manifest_fingerprint,
                    source_cleaning_policy_fingerprint=cleaning_policy_fingerprint,
                    grouping_confidence_classification=conf,
                )
            )

        if k > 1:
            cls_counts_map: Dict[str, int] = {}
            for cname in cls_labels:
                cls_counts_map[cname] = cls_counts_map.get(cname, 0) + 1
            chaining_rows.append({
                "similarity_group_id": gid,
                "policy_name": policy_name,
                "member_count": k,
                "accepted_edge_count": e_cnt,
                "complete_graph_edges": k * (k - 1) // 2,
                "transitive_implied_missing_edges": (k * (k - 1) // 2) - e_cnt,
                "graph_density": density,
                "graph_diameter": diameter,
                "bridge_edge_count": bridge_cnt,
                "chaining_risk_level": chain_level,
                "max_pairwise_rmse": round(max_rmse, 6),
                "min_pairwise_ssim": round(min_ssim, 6),
                "distinct_class_count": distinct_cls,
                "is_mixed_binary": is_mixed_bin,
                "class_composition": ";".join(f"{cn}:{ct}" for cn, ct in sorted(cls_counts_map.items())),
                "member_image_ids": ";".join(grp.original_image_ids),
            })

    groups.sort(key=lambda g: (-g.member_count, int(g.original_image_ids[0]), g.similarity_group_id))
    assignments.sort(key=lambda a: (int(a.original_image_id), a.original_sample_id))
    chaining_rows.sort(key=lambda r: (-int(r["member_count"]), -int(r["graph_diameter"]), r["similarity_group_id"]))

    minority_rows = assess_minority_class_impact(groups=groups)
    return GroupingBundle(
        policy_name=policy_name,
        groups=groups,
        assignments=assignments,
        chaining_rows=chaining_rows,
        minority_impact_rows=minority_rows,
        chaining_warnings=chaining_warnings,
    )


def detect_excluded_sample_bridges(
    original_groups: List[SimilarityGroup],
    eligible_bundle: GroupingBundle,
    samples_by_id: Dict[str, DatasetSampleRecord],
    reason_by_sid: Dict[str, str],
    eligible_set: Set[str],
    edges_original: List[SimilarityGraphEdge],
) -> List[Dict[str, Any]]:
    """Identify any Phase 4.5 excluded samples connecting otherwise separate eligible groups."""
    elig_group_by_sid = {a.original_sample_id: a.similarity_group_id for a in eligible_bundle.assignments}
    orig_adj: Dict[str, Set[str]] = {}
    for e in edges_original:
        orig_adj.setdefault(e.sample_id_a, set()).add(e.sample_id_b)
        orig_adj.setdefault(e.sample_id_b, set()).add(e.sample_id_a)

    bridge_rows: List[Dict[str, Any]] = []
    for ogrp in original_groups:
        if ogrp.is_singleton:
            continue
        excl_members = [sid for sid in ogrp.sample_ids if sid not in eligible_set]
        elig_members = [sid for sid in ogrp.sample_ids if sid in eligible_set]
        if not excl_members or not elig_members:
            continue

        distinct_elig_groups = sorted({elig_group_by_sid[sid] for sid in elig_members if sid in elig_group_by_sid})
        bridges_multiple_elig = len(distinct_elig_groups) > 1
        for ex_sid in excl_members:
            ex_rec = samples_by_id[ex_sid]
            connected_elig_neighbors = sorted(
                (n for n in orig_adj.get(ex_sid, set()) if n in eligible_set),
                key=lambda s: int(samples_by_id[s].original_image_id),
            )
            neighbor_groups = sorted({elig_group_by_sid[n] for n in connected_elig_neighbors})
            bridge_rows.append({
                "policy_name": eligible_bundle.policy_name,
                "original_component_id": ogrp.similarity_group_id,
                "original_component_size": ogrp.member_count,
                "excluded_sample_id": ex_sid,
                "excluded_image_id": ex_rec.original_image_id,
                "excluded_class_name": ex_rec.original_class_name,
                "phase45_exclusion_reason": reason_by_sid.get(ex_sid, "UNKNOWN"),
                "connected_eligible_image_ids": ";".join(samples_by_id[n].original_image_id for n in connected_elig_neighbors),
                "connected_eligible_group_ids": ";".join(neighbor_groups),
                "bridges_distinct_eligible_groups": len(neighbor_groups) > 1 or bridges_multiple_elig,
                "re_admitted_to_eligible": False,
                "leakage_implication": (
                    "CRITICAL_BRIDGE: Excluded copy links >=2 eligible groups in Original graph."
                    if (len(neighbor_groups) > 1 or bridges_multiple_elig)
                    else "NON_SPLITTING_ATTACHMENT: Connected only within a single eligible group."
                ),
            })

    bridge_rows.sort(key=lambda r: (not bool(r["bridges_distinct_eligible_groups"]), int(r["excluded_image_id"])))
    return bridge_rows


def assess_minority_class_impact(groups: List[SimilarityGroup]) -> List[Dict[str, Any]]:
    """Quantify per-class singleton counts, distinct effective groups, and concentration."""
    rows: List[Dict[str, Any]] = []
    for cid in sorted(ID_TO_CLASS_NAME.keys()):
        cname = ID_TO_CLASS_NAME[cid]
        elig_n = 0
        singleton_n = 0
        grouped_n = 0
        distinct_grps = 0
        max_grp_size = 0
        mixed_grps = 0
        max_class_members_in_one_grp = 0

        for grp in groups:
            cls_in_grp = sum(1 for lbl in grp.original_class_labels if lbl == cname)
            if cls_in_grp == 0:
                continue
            elig_n += cls_in_grp
            distinct_grps += 1
            if grp.is_singleton:
                singleton_n += cls_in_grp
            else:
                grouped_n += cls_in_grp
            if grp.member_count > max_grp_size:
                max_grp_size = grp.member_count
            if cls_in_grp > max_class_members_in_one_grp:
                max_class_members_in_one_grp = cls_in_grp
            if grp.is_mixed_class:
                mixed_grps += 1

        reduction_pct = ((elig_n - distinct_grps) / elig_n * 100.0) if elig_n > 0 else 0.0
        concentration_pct = (max_class_members_in_one_grp / elig_n * 100.0) if elig_n > 0 else 0.0
        is_minority = cname in {"Diode-Multi", "Soiling", "Hot-Spot-Multi", "Hot-Spot"}
        implication = (
            "Severe minority attention required in Phase 4.8 SGKF"
            if (is_minority and (grouped_n > 0 or mixed_grps > 0))
            else "Minimal grouping reduction; clean for StratifiedGroupKFold"
        )
        rows.append({
            "class_id": cid,
            "original_class_name": cname,
            "is_priority_minority": is_minority,
            "eligible_sample_count": elig_n,
            "singleton_samples": singleton_n,
            "grouped_samples": grouped_n,
            "distinct_similarity_groups": distinct_grps,
            "largest_group_size": max_grp_size,
            "largest_single_class_concentration_pct": round(concentration_pct, 4),
            "mixed_label_groups_containing_class": mixed_grps,
            "effective_independent_group_reduction_pct": round(reduction_pct, 4),
            "splitting_implication": implication,
        })
    return rows
