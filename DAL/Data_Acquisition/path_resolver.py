"""Dataset path resolution for Phase 4.1 acquisition verification."""

from dataclasses import dataclass
from pathlib import Path

from Contracts.dataset_contracts import DatasetAcquisitionConfig


@dataclass(frozen=True)
class ResolvedDatasetPaths:
    """Typed pathlib representation of resolved local dataset paths."""

    project_root: Path
    dataset_root: Path
    archive_path: Path
    extracted_dataset_path: Path
    image_directory_path: Path
    annotation_file_path: Path


def resolve_dataset_paths(config: DatasetAcquisitionConfig) -> ResolvedDatasetPaths:
    """Convert validated config path strings into normalized Path objects."""
    project_root = Path(config.project_root).resolve()

    def _to_path(raw: str) -> Path:
        p = Path(raw)
        return p.resolve() if p.is_absolute() else (project_root / p).resolve()

    return ResolvedDatasetPaths(
        project_root=project_root,
        dataset_root=_to_path(config.dataset_root_path),
        archive_path=_to_path(config.archive_path),
        extracted_dataset_path=_to_path(config.extracted_dataset_path),
        image_directory_path=_to_path(config.image_directory_path),
        annotation_file_path=_to_path(config.annotation_file_path),
    )
