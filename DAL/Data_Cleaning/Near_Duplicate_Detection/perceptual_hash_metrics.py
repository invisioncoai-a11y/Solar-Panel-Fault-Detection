"""Audit-only perceptual similarity hashes (aHash, dHash, pHash) via temporary LANCZOS resizing.

Documented Parameters & Limitations:
- Source arrays remain untouched (24x40 uint8); resized thumbnails exist solely inside transient calls.
- aHash: temporary resize to (8, 8) LANCZOS -> 64 bits (arr > mean).
- dHash: temporary resize to (9, 8) LANCZOS -> 64 bits (arr[:, 1:] > arr[:, :-1]).
- pHash: temporary resize to (32, 32) LANCZOS -> 2D Type-II orthonormal DCT -> top-left (8, 8) low-freq > median.
- Constant images yield zeroed hash bits (64 zeros) regardless of mean DC intensity; therefore
  perceptual hashes alone are never sufficient for grouping or exclusion.
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image
from scipy.fft import dctn

from Contracts.dataset_contracts import PerceptualHashMetrics


@dataclass(frozen=True)
class PerceptualHashTable:
    """Precomputed 64-bit hash matrices (N x 64 uint8) enabling O(1) batch Hamming lookups."""

    ahash_bits: np.ndarray
    dhash_bits: np.ndarray
    phash_bits: np.ndarray
    hash_bits: int


def compute_ahash_bits(img_u8: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute deterministic 64-bit Average Hash bit vector."""
    with Image.fromarray(img_u8, mode="L") as pil_img:
        thumb = np.asarray(
            pil_img.resize((hash_size, hash_size), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    if np.ptp(thumb) <= 1e-12:
        return np.zeros(hash_size * hash_size, dtype=np.uint8)
    return (thumb > np.mean(thumb)).astype(np.uint8).ravel()


def compute_dhash_bits(img_u8: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute deterministic 64-bit horizontal Difference Hash bit vector."""
    with Image.fromarray(img_u8, mode="L") as pil_img:
        thumb = np.asarray(
            pil_img.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    return (thumb[:, 1:] > thumb[:, :-1]).astype(np.uint8).ravel()


def compute_phash_bits(img_u8: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> np.ndarray:
    """Compute deterministic 64-bit DCT Perceptual Hash bit vector."""
    img_size = hash_size * highfreq_factor
    with Image.fromarray(img_u8, mode="L") as pil_img:
        thumb = np.asarray(
            pil_img.resize((img_size, img_size), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    dct = dctn(thumb, type=2, norm="ortho")
    low = dct[:hash_size, :hash_size]
    if np.ptp(low) <= 1e-12:
        return np.zeros(hash_size * hash_size, dtype=np.uint8)
    return (low > np.median(low)).astype(np.uint8).ravel()


def hamming_distance(bits_a: np.ndarray, bits_b: np.ndarray) -> int:
    """Compute exact Hamming distance between equal-length binary bit vectors."""
    if bits_a.shape != bits_b.shape:
        raise ValueError(f"Hash length mismatch: {bits_a.shape} vs {bits_b.shape}.")
    return int(np.count_nonzero(bits_a != bits_b))


def compute_single_pair_hash_metrics(
    img1_u8: np.ndarray,
    img2_u8: np.ndarray,
    hash_size: int = 8,
) -> PerceptualHashMetrics:
    """Compute aHash, dHash, and pHash Hamming distances for a single image pair."""
    ah = hamming_distance(compute_ahash_bits(img1_u8, hash_size), compute_ahash_bits(img2_u8, hash_size))
    dh = hamming_distance(compute_dhash_bits(img1_u8, hash_size), compute_dhash_bits(img2_u8, hash_size))
    ph = hamming_distance(compute_phash_bits(img1_u8, hash_size), compute_phash_bits(img2_u8, hash_size))
    return PerceptualHashMetrics(
        ahash_hamming=ah,
        dhash_hamming=dh,
        phash_hamming=ph,
        min_hamming=min(ah, dh, ph),
        hash_bits=hash_size * hash_size,
    )


def precompute_perceptual_hash_table(
    images_u8: np.ndarray,
    hash_size: int = 8,
) -> PerceptualHashTable:
    """Precompute aHash, dHash, and pHash 64-bit vectors for all cached images."""
    n = images_u8.shape[0]
    bits_len = hash_size * hash_size
    ah_mat = np.empty((n, bits_len), dtype=np.uint8)
    dh_mat = np.empty((n, bits_len), dtype=np.uint8)
    ph_mat = np.empty((n, bits_len), dtype=np.uint8)

    for i in range(n):
        img = images_u8[i]
        ah_mat[i] = compute_ahash_bits(img, hash_size=hash_size)
        dh_mat[i] = compute_dhash_bits(img, hash_size=hash_size)
        ph_mat[i] = compute_phash_bits(img, hash_size=hash_size)

    return PerceptualHashTable(
        ahash_bits=ah_mat,
        dhash_bits=dh_mat,
        phash_bits=ph_mat,
        hash_bits=bits_len,
    )


def compute_batch_hash_metrics(
    hash_table: PerceptualHashTable,
    indices_a: np.ndarray,
    indices_b: np.ndarray,
) -> List[PerceptualHashMetrics]:
    """Compute pairwise Hamming distances vectorized from precomputed bit matrices."""
    if len(indices_a) == 0:
        return []
    ah_d = np.count_nonzero(hash_table.ahash_bits[indices_a] != hash_table.ahash_bits[indices_b], axis=1)
    dh_d = np.count_nonzero(hash_table.dhash_bits[indices_a] != hash_table.dhash_bits[indices_b], axis=1)
    ph_d = np.count_nonzero(hash_table.phash_bits[indices_a] != hash_table.phash_bits[indices_b], axis=1)

    return [
        PerceptualHashMetrics(
            ahash_hamming=int(ah_d[k]),
            dhash_hamming=int(dh_d[k]),
            phash_hamming=int(ph_d[k]),
            min_hamming=int(min(ah_d[k], dh_d[k], ph_d[k])),
            hash_bits=hash_table.hash_bits,
        )
        for k in range(len(indices_a))
    ]
