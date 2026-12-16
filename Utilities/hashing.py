"""Cryptographic streaming and buffer hashing helpers for integrity verification."""

import hashlib
import json
from pathlib import Path
from typing import Any


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using fixed-size streaming reads."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of an in-memory bytes buffer."""
    return hashlib.sha256(data).hexdigest()


def compute_canonical_json_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest over sorted canonical JSON."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
