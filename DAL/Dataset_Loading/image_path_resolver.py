"""Safe relative image path resolution with path-traversal protection."""

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import List, Optional


@dataclass(frozen=True)
class ResolvedImagePathResult:
    """Result of validating and resolving an annotation's relative image path."""

    original_image_id: str
    relative_image_path: str
    resolved_path: Optional[Path]
    path_valid: bool
    errors: List[str] = field(default_factory=list)


def resolve_safe_image_path(
    extracted_dataset_path: Path,
    image_directory_path: Path,
    relative_image_path: str,
    original_image_id: str,
) -> ResolvedImagePathResult:
    """Resolve `relative_image_path` safely inside `image_directory_path`, rejecting traversal."""
    errors: List[str] = []
    rel_clean = (relative_image_path or "").strip()

    if not rel_clean:
        errors.append(f"Empty image path for image ID '{original_image_id}'.")
        return ResolvedImagePathResult(original_image_id, rel_clean, None, False, errors)

    if "\\" in rel_clean or rel_clean.startswith("/") or ":" in rel_clean:
        errors.append(f"Invalid relative path format '{rel_clean}' for ID '{original_image_id}'.")
        return ResolvedImagePathResult(original_image_id, rel_clean, None, False, errors)

    posix = PurePosixPath(rel_clean)
    if ".." in posix.parts:
        errors.append(f"Path traversal segment '..' rejected in '{rel_clean}' for ID '{original_image_id}'.")
        return ResolvedImagePathResult(original_image_id, rel_clean, None, False, errors)

    if posix.suffix.lower() != ".jpg":
        errors.append(f"Expected '.jpg' filename extension in '{rel_clean}' for ID '{original_image_id}'.")

    if posix.stem != original_image_id:
        errors.append(
            f"Filename stem '{posix.stem}' does not match image ID '{original_image_id}'."
        )

    ext_root = Path(extracted_dataset_path).resolve()
    img_root = Path(image_directory_path).resolve()
    candidate = (ext_root / posix.as_posix()).resolve()

    if not candidate.is_relative_to(img_root):
        errors.append(
            f"Resolved path '{candidate}' escapes configured image directory '{img_root}'."
        )
        return ResolvedImagePathResult(original_image_id, rel_clean, None, False, errors)

    return ResolvedImagePathResult(
        original_image_id=original_image_id,
        relative_image_path=rel_clean,
        resolved_path=candidate,
        path_valid=len(errors) == 0,
        errors=errors,
    )
