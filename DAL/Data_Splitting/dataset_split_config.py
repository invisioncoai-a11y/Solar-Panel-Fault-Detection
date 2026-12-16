"""Runtime configuration helper and registry resolver for Phase 4.8 Dataset Splitting."""

import json
from pathlib import Path
from typing import Tuple

from Contracts.dataset_contracts import DatasetSplittingConfig


def resolve_expected_version_fingerprint(split_config: DatasetSplittingConfig) -> Tuple[str, str]:
    """Resolve and validate the target clean dataset version fingerprint from config/registry."""
    src_dir = Path(split_config.source_version_dir).resolve()
    fp_file = src_dir / "dataset_version_fingerprint.sha256"
    if not fp_file.is_file():
        raise FileNotFoundError(
            f"Missing Phase 4.7 version fingerprint file: {fp_file}. Run Phase 4.7 first."
        )
    actual_fp = fp_file.read_text(encoding="utf-8").strip().split()[0].lower()

    reg_path = (
        Path(split_config.project_root).resolve() / "dataset" / "processed" / "dataset_version_registry.json"
    )
    if reg_path.is_file():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        v_entry = reg.get("versions", {}).get(split_config.source_dataset_version, {})
        reg_fp = str(v_entry.get("dataset_version_fingerprint", "")).strip().lower()
        if reg_fp and reg_fp != actual_fp:
            raise RuntimeError(
                f"Dataset version registry mismatch for '{split_config.source_dataset_version}': "
                f"registry={reg_fp} vs file={actual_fp}."
            )
        if v_entry and str(v_entry.get("status", "")) != "REGISTERED_AND_VERIFIED":
            raise RuntimeError(
                f"Dataset version '{split_config.source_dataset_version}' status is '{v_entry.get('status')}'."
            )

    if split_config.expected_dataset_version_fingerprint != "verify_from_registry":
        if actual_fp != split_config.expected_dataset_version_fingerprint:
            raise RuntimeError(
                f"Dataset version fingerprint mismatch: expected {split_config.expected_dataset_version_fingerprint}, "
                f"got {actual_fp}."
            )

    return actual_fp, str(src_dir)
