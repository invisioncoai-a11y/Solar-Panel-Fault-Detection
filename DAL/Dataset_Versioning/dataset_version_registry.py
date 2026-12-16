"""Atomic immutable registry tracking verified dataset versions under dataset/processed/."""

import json
from pathlib import Path
from typing import Any, Dict

from Contracts.dataset_contracts import DatasetVersioningConfig
from Utilities.io_utils import atomic_write_json


def register_dataset_version(
    ver_config: DatasetVersioningConfig,
    version_fingerprint: str,
    retained_count: int,
    excluded_count: int,
    total_original_count: int,
    similarity_groups_count: int,
    accepted_edges_count: int,
    source_fingerprints: Dict[str, str],
) -> str:
    """Register validated clean_19972 (and immutable original_20000 baseline) in registry JSON."""
    reg_path = Path(ver_config.registry_path).resolve()
    reg_path.parent.mkdir(parents=True, exist_ok=True)

    registry: Dict[str, Any] = {"schema_version": "1.0.0", "versions": {}}
    if reg_path.is_file():
        loaded = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("versions"), dict):
            registry = loaded

    versions = registry["versions"]
    tgt = ver_config.target_dataset_version
    if not ver_config.allow_incompatible_overwrite and tgt in versions:
        prev_fp = str(versions[tgt].get("dataset_version_fingerprint", ""))
        if prev_fp and prev_fp != version_fingerprint:
            raise RuntimeError(
                f"Registry already holds incompatible '{tgt}' ({prev_fp} != {version_fingerprint}). "
                "Refusing overwrite."
            )

    if ver_config.source_dataset_version not in versions:
        versions[ver_config.source_dataset_version] = {
            "dataset_version": ver_config.source_dataset_version,
            "sample_count": total_original_count,
            "manifest_fingerprint": source_fingerprints["manifest_fingerprint"],
            "manifest_dir": "dataset/processed/manifests/original_20000",
            "status": "IMMUTABLE_SOURCE_VERIFIED",
        }

    versions[tgt] = {
        "dataset_version": tgt,
        "source_dataset_version": ver_config.source_dataset_version,
        "approved_grouping_policy_name": ver_config.approved_grouping_policy_name,
        "grouping_policy_version": ver_config.grouping_policy_version,
        "sample_count": retained_count,
        "excluded_count": excluded_count,
        "similarity_groups_count": similarity_groups_count,
        "accepted_edges_count": accepted_edges_count,
        "dataset_version_fingerprint": version_fingerprint,
        "source_fingerprints": source_fingerprints,
        "version_dir": "dataset/processed/clean_19972",
        "materialization_mode": "logical_manifest_only_zero_image_copy",
        "status": "REGISTERED_AND_VERIFIED",
    }

    atomic_write_json(reg_path, registry)
    return str(reg_path)
