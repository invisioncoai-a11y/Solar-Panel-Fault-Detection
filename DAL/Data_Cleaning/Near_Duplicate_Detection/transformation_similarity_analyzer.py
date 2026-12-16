"""Audit-only transformation-aware similarity detector (flips, 180-rot, intensity offsets, 1px shift).

Results remain strictly quarantined to audit tables and are never used to augment training data
or merge groups automatically in the primary native policy.
"""

from typing import Dict, List, Set, Tuple

import numpy as np

from Contracts.dataset_contracts import (
    DatasetSampleRecord,
    TransformationSimilarityRecord,
)


def _pair_key(sid1: str, sid2: str) -> Tuple[str, str]:
    return (sid1, sid2) if sid1 < sid2 else (sid2, sid1)


def _scan_transform_against_native(
    images_u8: np.ndarray,
    transformed_u8: np.ndarray,
    transform_name: str,
    samples: List[DatasetSampleRecord],
    eligibility_by_sid: Dict[str, str],
    native_rmse_map: Dict[Tuple[str, str], float],
    max_rmse: float,
    block_size: int = 512,
    min_std_filter: float = 3.0,
) -> List[TransformationSimilarityRecord]:
    """Find unordered pairs (i < j) matching closer under `transformed_u8[j]` than native pixels."""
    n = images_u8.shape[0]
    if n < 2:
        return []
    d = int(images_u8.shape[1] * images_u8.shape[2])
    x64 = images_u8.reshape(n, d).astype(np.float64)
    xt64 = transformed_u8.reshape(n, d).astype(np.float64)
    stds = np.std(x64, axis=1)
    norms = np.sum(x64 * x64, axis=1)
    norms_t = np.sum(xt64 * xt64, axis=1)

    sse_limit = float(d) * ((max_rmse + 1e-4) ** 2)
    sse_exact_limit = int(np.floor(float(d) * (max_rmse ** 2) + 1e-9))

    seen: Set[Tuple[str, str]] = set()
    records: List[TransformationSimilarityRecord] = []

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        blk_rows = end - start
        d2 = norms[start:end, None] + norms_t[None, start:] - 2.0 * (x64[start:end] @ xt64[start:].T)
        tril_r, tril_c = np.tril_indices(blk_rows, k=0)
        d2[tril_r, tril_c] = np.inf

        hit_r, hit_c = np.where(d2 <= sse_limit)
        if len(hit_r) == 0:
            continue

        gi = start + hit_r
        gj = start + hit_c
        diff_t = (
            images_u8[gi].reshape(-1, d).astype(np.int64)
            - transformed_u8[gj].reshape(-1, d).astype(np.int64)
        )
        exact_sse_t = np.sum(diff_t * diff_t, axis=1)

        for pos in np.where(exact_sse_t <= sse_exact_limit)[0]:
            ia = int(gi[pos])
            ib = int(gj[pos])
            min_std = float(min(stds[ia], stds[ib]))
            if min_std < min_std_filter:
                continue

            sa = samples[ia]
            sb = samples[ib]
            pk = _pair_key(sa.sample_id, sb.sample_id)
            if pk in seen:
                continue

            nat_diff = images_u8[ia].astype(np.int64) - images_u8[ib].astype(np.int64)
            nat_rmse = float(np.sqrt(np.mean(nat_diff * nat_diff, dtype=np.float64)))
            tr_rmse = float(np.sqrt(exact_sse_t[pos] / d))
            # Only report transform matches genuinely tighter than native pixels by >= 0.25 RMSE
            if nat_rmse <= tr_rmse + 0.25:
                continue

            seen.add(pk)
            if int(sa.original_image_id) > int(sb.original_image_id):
                sa, sb = sb, sa
            el_a = eligibility_by_sid.get(sa.sample_id, "RETAIN")
            el_b = eligibility_by_sid.get(sb.sample_id, "RETAIN")
            tr_abs = np.abs(diff_t[pos])
            mean_off = float(np.mean(images_u8[ib].astype(np.float64)) - np.mean(images_u8[ia].astype(np.float64)))

            records.append(
                TransformationSimilarityRecord(
                    canonical_pair_id=f"{pk[0]}__{pk[1]}",
                    transform_name=transform_name,
                    sample_id_a=sa.sample_id,
                    sample_id_b=sb.sample_id,
                    image_id_a=sa.original_image_id,
                    image_id_b=sb.original_image_id,
                    class_name_a=sa.original_class_name,
                    class_name_b=sb.original_class_name,
                    binary_label_a=sa.binary_label_id,
                    binary_label_b=sb.binary_label_id,
                    both_eligible=(el_a == "RETAIN" and el_b == "RETAIN"),
                    native_rmse=round(native_rmse_map.get(pk, nat_rmse), 6),
                    transformed_rmse=round(tr_rmse, 6),
                    transformed_mae=round(float(np.mean(tr_abs)), 6),
                    transformed_max_abs_diff=int(np.max(tr_abs)),
                    min_component_std=round(min_std, 4),
                    mean_intensity_offset=round(mean_off, 4),
                    audit_note=(
                        f"Audit-only {transform_name} match (min_std={min_std:.2f}); "
                        "not auto-grouped due to symmetry false-positive risk."
                    ),
                )
            )
    return records


def _scan_global_offset_matches(
    images_u8: np.ndarray,
    samples: List[DatasetSampleRecord],
    eligibility_by_sid: Dict[str, str],
    max_rmse_offset: float,
    block_size: int = 512,
    min_std_filter: float = 4.0,
) -> List[TransformationSimilarityRecord]:
    """Detect non-uniform images matching under global constant brightness offset (zero-mean RMSE)."""
    n = images_u8.shape[0]
    if n < 2:
        return []
    d = int(images_u8.shape[1] * images_u8.shape[2])
    x64 = images_u8.reshape(n, d).astype(np.float64)
    means = np.mean(x64, axis=1)
    stds = np.std(x64, axis=1)
    x_zm = x64 - means[:, None]
    norms_zm = np.sum(x_zm * x_zm, axis=1)

    eff_limit = min(1.0, max_rmse_offset)
    sse_limit = float(d) * (eff_limit ** 2) + 1e-9
    records: List[TransformationSimilarityRecord] = []

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        blk_rows = end - start
        d2 = norms_zm[start:end, None] + norms_zm[None, start:] - 2.0 * (x_zm[start:end] @ x_zm[start:].T)
        tril_r, tril_c = np.tril_indices(blk_rows, k=0)
        d2[tril_r, tril_c] = np.inf

        hit_r, hit_c = np.where(d2 <= sse_limit)
        for hr, hc in zip(hit_r, hit_c):
            ia = start + int(hr)
            ib = start + int(hc)
            min_std = float(min(stds[ia], stds[ib]))
            mean_off = float(means[ib] - means[ia])
            # Exclude uniform blank panels & tiny rounding shifts already caught natively
            if min_std < min_std_filter or abs(mean_off) < 2.0:
                continue

            diff_nat = x64[ia] - x64[ib]
            nat_rmse = float(np.sqrt(np.mean(diff_nat * diff_nat)))
            diff_zm = diff_nat + mean_off
            tr_rmse = float(np.sqrt(np.mean(diff_zm * diff_zm)))
            if tr_rmse > eff_limit + 1e-6 or nat_rmse <= tr_rmse + 1.0:
                continue

            sa, sb = samples[ia], samples[ib]
            if int(sa.original_image_id) > int(sb.original_image_id):
                sa, sb = sb, sa
            pk = _pair_key(sa.sample_id, sb.sample_id)
            el_a = eligibility_by_sid.get(sa.sample_id, "RETAIN")
            el_b = eligibility_by_sid.get(sb.sample_id, "RETAIN")
            tr_abs = np.abs(diff_zm)
            records.append(
                TransformationSimilarityRecord(
                    canonical_pair_id=f"{pk[0]}__{pk[1]}",
                    transform_name="global_intensity_offset",
                    sample_id_a=sa.sample_id,
                    sample_id_b=sb.sample_id,
                    image_id_a=sa.original_image_id,
                    image_id_b=sb.original_image_id,
                    class_name_a=sa.original_class_name,
                    class_name_b=sb.original_class_name,
                    binary_label_a=sa.binary_label_id,
                    binary_label_b=sb.binary_label_id,
                    both_eligible=(el_a == "RETAIN" and el_b == "RETAIN"),
                    native_rmse=round(nat_rmse, 6),
                    transformed_rmse=round(tr_rmse, 6),
                    transformed_mae=round(float(np.mean(tr_abs)), 6),
                    transformed_max_abs_diff=int(np.round(np.max(tr_abs))),
                    min_component_std=round(min_std, 4),
                    mean_intensity_offset=round(mean_off, 4),
                    audit_note="Mean-centered global brightness shift match; audit-only.",
                )
            )
    return records


def run_transformation_similarity_audit(
    images_u8: np.ndarray,
    samples: List[DatasetSampleRecord],
    eligibility_by_sid: Dict[str, str],
    native_idx_a: np.ndarray,
    native_idx_b: np.ndarray,
    transform_rmse_threshold: float,
    block_size: int = 512,
) -> List[TransformationSimilarityRecord]:
    """Audit hflip, vflip, rot180, global intensity offsets, and 1px candidate translations."""
    native_rmse_map: Dict[Tuple[str, str], float] = {}
    records: List[TransformationSimilarityRecord] = []

    hflip_u8 = images_u8[:, :, ::-1].copy()
    vflip_u8 = images_u8[:, ::-1, :].copy()
    rot180_u8 = images_u8[:, ::-1, ::-1].copy()

    records.extend(
        _scan_transform_against_native(
            images_u8, hflip_u8, "hflip", samples, eligibility_by_sid,
            native_rmse_map, max_rmse=transform_rmse_threshold, block_size=block_size,
        )
    )
    records.extend(
        _scan_transform_against_native(
            images_u8, vflip_u8, "vflip", samples, eligibility_by_sid,
            native_rmse_map, max_rmse=transform_rmse_threshold, block_size=block_size,
        )
    )
    records.extend(
        _scan_transform_against_native(
            images_u8, rot180_u8, "rot180", samples, eligibility_by_sid,
            native_rmse_map, max_rmse=transform_rmse_threshold, block_size=block_size,
        )
    )
    records.extend(
        _scan_global_offset_matches(
            images_u8, samples, eligibility_by_sid,
            max_rmse_offset=transform_rmse_threshold, block_size=block_size,
        )
    )

    # Check 1-pixel spatial translations on native candidate pairs (interior 38x22 patch)
    shifts = (("translate_y_-1", -1, 0), ("translate_y_+1", 1, 0), ("translate_x_-1", 0, -1), ("translate_x_+1", 0, 1))
    for ia, ib in zip(native_idx_a, native_idx_b):
        im1 = images_u8[int(ia)].astype(np.int64)
        im2 = images_u8[int(ib)].astype(np.int64)
        min_std = float(min(np.std(im1), np.std(im2)))
        if min_std < 3.0:
            continue
        nat_rmse = float(np.sqrt(np.mean((im1 - im2) ** 2)))
        core1 = im1[1:-1, 1:-1]
        best_tr = None
        for tname, dy, dx in shifts:
            patch2 = im2[1 + dy : im2.shape[0] - 1 + dy, 1 + dx : im2.shape[1] - 1 + dx]
            diff_p = core1 - patch2
            tr_rmse = float(np.sqrt(np.mean(diff_p * diff_p)))
            if tr_rmse <= transform_rmse_threshold and tr_rmse <= nat_rmse - 0.5:
                if best_tr is None or tr_rmse < best_tr[1]:
                    best_tr = (tname, tr_rmse, diff_p)
        if best_tr is not None:
            tname, tr_rmse, diff_p = best_tr
            sa, sb = samples[int(ia)], samples[int(ib)]
            if int(sa.original_image_id) > int(sb.original_image_id):
                sa, sb = sb, sa
            pk = _pair_key(sa.sample_id, sb.sample_id)
            el_a = eligibility_by_sid.get(sa.sample_id, "RETAIN")
            el_b = eligibility_by_sid.get(sb.sample_id, "RETAIN")
            abs_p = np.abs(diff_p)
            records.append(
                TransformationSimilarityRecord(
                    canonical_pair_id=f"{pk[0]}__{pk[1]}",
                    transform_name=tname,
                    sample_id_a=sa.sample_id,
                    sample_id_b=sb.sample_id,
                    image_id_a=sa.original_image_id,
                    image_id_b=sb.original_image_id,
                    class_name_a=sa.original_class_name,
                    class_name_b=sb.original_class_name,
                    binary_label_a=sa.binary_label_id,
                    binary_label_b=sb.binary_label_id,
                    both_eligible=(el_a == "RETAIN" and el_b == "RETAIN"),
                    native_rmse=round(nat_rmse, 6),
                    transformed_rmse=round(tr_rmse, 6),
                    transformed_mae=round(float(np.mean(abs_p)), 6),
                    transformed_max_abs_diff=int(np.max(abs_p)),
                    min_component_std=round(min_std, 4),
                    mean_intensity_offset=round(float(np.mean(im2) - np.mean(im1)), 4),
                    audit_note="1-pixel shift alignment check on native candidate; audit-only.",
                )
            )

    records.sort(key=lambda r: (r.transform_name, r.transformed_rmse, r.canonical_pair_id))
    return records
