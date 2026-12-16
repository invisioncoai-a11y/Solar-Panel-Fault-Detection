"""Exact byte-level and NumPy pixel-array equality verifier for candidate duplicate groups."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from Contracts.dataset_contracts import DatasetSampleRecord, ExactMatchVerificationResult
from DAL.Dataset_Loading.image_loader import load_native_image


def verify_binary_candidate_group(
    group_id: str,
    members: List[DatasetSampleRecord],
    extracted_root: Path,
) -> ExactMatchVerificationResult:
    """Read raw file bytes of candidate group members and confirm exact byte equality."""
    ext_root = Path(extracted_root).resolve()
    try:
        ref_path = (ext_root / members[0].relative_image_path).resolve()
        ref_bytes = ref_path.read_bytes()
        ref_size = len(ref_bytes)
    except OSError as exc:
        return ExactMatchVerificationResult(
            candidate_group_id=group_id, candidate_type="binary", member_count=len(members),
            file_size_equal=False, byte_equal=False, shape_equal=None, dtype_equal=None,
            pixel_array_equal=None, passed=False, failure_reason=f"I/O error reading reference file: {exc}",
        )

    size_equal = True
    byte_equal = True
    reasons: List[str] = []

    for m in members[1:]:
        cand_path = (ext_root / m.relative_image_path).resolve()
        try:
            cand_bytes = cand_path.read_bytes()
        except OSError as exc:
            return ExactMatchVerificationResult(
                candidate_group_id=group_id, candidate_type="binary", member_count=len(members),
                file_size_equal=False, byte_equal=False, shape_equal=None, dtype_equal=None,
                pixel_array_equal=None, passed=False, failure_reason=f"I/O error on {m.sample_id}: {exc}",
            )
        if len(cand_bytes) != ref_size:
            size_equal = False
            reasons.append(f"File size mismatch {m.sample_id}={len(cand_bytes)} vs ref={ref_size}")
        if cand_bytes != ref_bytes:
            byte_equal = False
            reasons.append(f"Byte content mismatch between {m.sample_id} and {members[0].sample_id}")

    passed = size_equal and byte_equal
    return ExactMatchVerificationResult(
        candidate_group_id=group_id,
        candidate_type="binary",
        member_count=len(members),
        file_size_equal=size_equal,
        byte_equal=byte_equal,
        shape_equal=None,
        dtype_equal=None,
        pixel_array_equal=None,
        passed=passed,
        failure_reason="; ".join(reasons),
    )


def verify_pixel_candidate_group(
    group_id: str,
    members: List[DatasetSampleRecord],
    extracted_root: Path,
) -> ExactMatchVerificationResult:
    """Decode candidate pixel duplicate group natively and confirm exact np.array_equal equality."""
    ext_root = Path(extracted_root).resolve()
    ref_res = load_native_image((ext_root / members[0].relative_image_path).resolve())
    if not ref_res.decoded_ok or ref_res.array is None:
        return ExactMatchVerificationResult(
            candidate_group_id=group_id, candidate_type="pixel", member_count=len(members),
            file_size_equal=None, byte_equal=None, shape_equal=False, dtype_equal=False,
            pixel_array_equal=False, passed=False,
            failure_reason=f"Decode failure on {members[0].sample_id}: {ref_res.errors}",
        )

    ref_arr = ref_res.array
    shape_ok = True
    dtype_ok = True
    array_ok = True
    reasons: List[str] = []

    for m in members[1:]:
        cand_res = load_native_image((ext_root / m.relative_image_path).resolve())
        if not cand_res.decoded_ok or cand_res.array is None:
            return ExactMatchVerificationResult(
                candidate_group_id=group_id, candidate_type="pixel", member_count=len(members),
                file_size_equal=None, byte_equal=None, shape_equal=False, dtype_equal=False,
                pixel_array_equal=False, passed=False,
                failure_reason=f"Decode failure on {m.sample_id}: {cand_res.errors}",
            )
        cand_arr = cand_res.array
        if cand_arr.shape != ref_arr.shape:
            shape_ok = False
            reasons.append(f"Shape mismatch {m.sample_id}={cand_arr.shape} vs ref={ref_arr.shape}")
        if cand_arr.dtype != ref_arr.dtype:
            dtype_ok = False
            reasons.append(f"Dtype mismatch {m.sample_id}={cand_arr.dtype} vs ref={ref_arr.dtype}")
        if not (shape_ok and dtype_ok and np.array_equal(cand_arr, ref_arr)):
            array_ok = False
            reasons.append(f"Pixel array mismatch between {m.sample_id} and {members[0].sample_id}")

    passed = shape_ok and dtype_ok and array_ok
    return ExactMatchVerificationResult(
        candidate_group_id=group_id,
        candidate_type="pixel",
        member_count=len(members),
        file_size_equal=None,
        byte_equal=None,
        shape_equal=shape_ok,
        dtype_equal=dtype_ok,
        pixel_array_equal=array_ok,
        passed=passed,
        failure_reason="; ".join(reasons),
    )


def verify_all_candidate_groups(
    binary_members: Dict[str, List[DatasetSampleRecord]],
    pixel_members: Dict[str, List[DatasetSampleRecord]],
    extracted_root: Path,
    verify_bytes: bool = True,
    verify_pixels: bool = True,
) -> Tuple[List[ExactMatchVerificationResult], Dict[str, ExactMatchVerificationResult]]:
    """Verify every binary and pixel candidate group without touching non-duplicate images."""
    results: List[ExactMatchVerificationResult] = []
    by_gid: Dict[str, ExactMatchVerificationResult] = {}

    if verify_bytes:
        for gid, members in binary_members.items():
            res = verify_binary_candidate_group(gid, members, extracted_root)
            results.append(res)
            by_gid[gid] = res

    if verify_pixels:
        for gid, members in pixel_members.items():
            res = verify_pixel_candidate_group(gid, members, extracted_root)
            results.append(res)
            by_gid[gid] = res

    return results, by_gid
