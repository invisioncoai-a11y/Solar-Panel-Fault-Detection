"""Archive cryptographic integrity verification using streaming SHA-256."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from DAL.Data_Acquisition.archive_discovery import ArchiveDiscoveryReport
from Utilities.hashing import compute_file_sha256


@dataclass(frozen=True)
class ChecksumVerificationReport:
    """Result of streaming SHA-256 checksum verification on the original archive."""

    archive_path: Path
    actual_sha256: str
    expected_sha256: str
    checksum_matched: bool
    status: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def verify_archive_checksum(
    archive_report: ArchiveDiscoveryReport,
    expected_sha256: str,
    chunk_size: int = 1024 * 1024,
) -> ChecksumVerificationReport:
    """Verify original archive integrity using fixed-chunk streaming SHA-256."""
    expected_clean = expected_sha256.strip().lower()
    errors: List[str] = []
    warnings: List[str] = []

    if not archive_report.exists or not archive_report.is_file or not archive_report.is_readable:
        errors.append(
            f"Cannot compute SHA-256: archive unavailable or unreadable at {archive_report.archive_path}."
        )
        return ChecksumVerificationReport(
            archive_path=archive_report.archive_path,
            actual_sha256="",
            expected_sha256=expected_clean,
            checksum_matched=False,
            status="FAILED_ARCHIVE_UNAVAILABLE",
            errors=errors,
            warnings=warnings,
        )

    try:
        actual_sha = compute_file_sha256(archive_report.archive_path, chunk_size=chunk_size).lower()
    except OSError as exc:
        errors.append(f"SHA-256 calculation failed for {archive_report.archive_path}: {exc}")
        return ChecksumVerificationReport(
            archive_path=archive_report.archive_path,
            actual_sha256="",
            expected_sha256=expected_clean,
            checksum_matched=False,
            status="FAILED_IO_ERROR",
            errors=errors,
            warnings=warnings,
        )

    if actual_sha != expected_clean:
        errors.append(
            f"Archive SHA-256 mismatch for {archive_report.archive_path}: "
            f"expected {expected_clean}, computed {actual_sha}."
        )
        return ChecksumVerificationReport(
            archive_path=archive_report.archive_path,
            actual_sha256=actual_sha,
            expected_sha256=expected_clean,
            checksum_matched=False,
            status="FAILED_CHECKSUM_MISMATCH",
            errors=errors,
            warnings=warnings,
        )

    return ChecksumVerificationReport(
        archive_path=archive_report.archive_path,
        actual_sha256=actual_sha,
        expected_sha256=expected_clean,
        checksum_matched=True,
        status="VERIFIED",
        errors=errors,
        warnings=warnings,
    )
