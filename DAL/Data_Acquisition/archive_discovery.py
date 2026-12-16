"""Original dataset ZIP archive discovery and readability checks."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class ArchiveDiscoveryReport:
    """Discovery result for the original compressed dataset archive."""

    archive_path: Path
    exists: bool
    is_file: bool
    is_readable: bool
    file_size_bytes: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def discover_archive(archive_path: Path) -> ArchiveDiscoveryReport:
    """Verify archive presence, readability, and non-zero byte size without extraction."""
    errors: List[str] = []
    warnings: List[str] = []
    path = Path(archive_path)

    if not path.exists():
        errors.append(f"Original dataset archive not found: {path}.")
        return ArchiveDiscoveryReport(path, False, False, False, 0, errors, warnings)

    if not path.is_file():
        errors.append(f"Configured archive path is not a regular file: {path}.")
        return ArchiveDiscoveryReport(path, True, False, False, 0, errors, warnings)

    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            handle.read(4)
        is_readable = True
    except OSError as exc:
        errors.append(f"Unable to read original archive '{path}': {exc}")
        return ArchiveDiscoveryReport(path, True, True, False, 0, errors, warnings)

    if file_size <= 0:
        errors.append(f"Original archive '{path}' is empty (0 bytes).")

    return ArchiveDiscoveryReport(path, True, True, is_readable, file_size, errors, warnings)
