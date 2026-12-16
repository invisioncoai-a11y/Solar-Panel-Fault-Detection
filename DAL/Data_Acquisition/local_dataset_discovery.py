"""Local dataset root discovery without automatic downloading or cloning."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class LocalDatasetDiscoveryReport:
    """Discovery result for the local benchmark root directory."""

    dataset_root: Path
    exists: bool
    is_directory: bool
    is_available: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def discover_local_dataset(dataset_root: Path) -> LocalDatasetDiscoveryReport:
    """Locate the local dataset root directory without network acquisition."""
    errors: List[str] = []
    warnings: List[str] = []
    root = Path(dataset_root)

    if not root.exists():
        errors.append(
            f"Local dataset root directory not found: {root}. "
            "Automatic download/git clone is disabled by Phase 4.1 policy."
        )
        return LocalDatasetDiscoveryReport(root, False, False, False, errors, warnings)

    if not root.is_dir():
        errors.append(f"Configured dataset root path is not a directory: {root}.")
        return LocalDatasetDiscoveryReport(root, True, False, False, errors, warnings)

    return LocalDatasetDiscoveryReport(root, True, True, True, errors, warnings)
