"""One-to-one image-to-annotation mapping and orphan/duplicate detection."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set

from DAL.Dataset_Loading.annotation_parser import AnnotationParseSummary, ParsedAnnotationEntry
from DAL.Dataset_Loading.image_path_resolver import ResolvedImagePathResult, resolve_safe_image_path


@dataclass(frozen=True)
class MappedSamplePair:
    """Pair tying one parsed annotation record to its safe resolved image path."""

    annotation: ParsedAnnotationEntry
    path_result: ResolvedImagePathResult
    image_exists: bool


@dataclass(frozen=True)
class AnnotationMappingReport:
    """Comprehensive image-to-annotation mapping diagnostic report."""

    mapped_pairs: List[MappedSamplePair]
    total_disk_images: int
    matched_count: int
    images_without_annotations: List[str] = field(default_factory=list)
    annotations_without_images: List[str] = field(default_factory=list)
    duplicate_image_ids: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def map_annotations_to_images(
    parse_summary: AnnotationParseSummary,
    extracted_dataset_path: Path,
    image_directory_path: Path,
) -> AnnotationMappingReport:
    """Establish 1-to-1 correspondence between original annotations and disk JPEG files."""
    img_dir = Path(image_directory_path).resolve()
    disk_files = sorted(img_dir.glob("*.jpg")) if img_dir.is_dir() else []
    disk_by_resolved: Dict[Path, Path] = {p.resolve(): p for p in disk_files}

    seen_ids: Set[str] = set()
    dup_ids: List[str] = []
    mapped_pairs: List[MappedSamplePair] = []
    annotated_resolved_paths: Set[Path] = set()
    annotations_without_images: List[str] = []
    errors: List[str] = []
    warnings: List[str] = []

    for entry in parse_summary.entries:
        if entry.original_image_id in seen_ids:
            dup_ids.append(entry.original_image_id)
        seen_ids.add(entry.original_image_id)

        path_res = resolve_safe_image_path(
            extracted_dataset_path=extracted_dataset_path,
            image_directory_path=image_directory_path,
            relative_image_path=entry.relative_image_path,
            original_image_id=entry.original_image_id,
        )
        img_exists = bool(
            path_res.path_valid and path_res.resolved_path is not None and path_res.resolved_path.is_file()
        )
        if path_res.resolved_path is not None:
            annotated_resolved_paths.add(path_res.resolved_path)
        if not img_exists:
            annotations_without_images.append(entry.original_image_id)

        mapped_pairs.append(
            MappedSamplePair(annotation=entry, path_result=path_res, image_exists=img_exists)
        )

    images_without_annotations = sorted(
        str(p.relative_to(Path(extracted_dataset_path).resolve()).as_posix())
        for resolved_p, p in disk_by_resolved.items()
        if resolved_p not in annotated_resolved_paths
    )

    if dup_ids:
        errors.append(f"Detected duplicate image IDs during mapping: {dup_ids[:10]}")
    if annotations_without_images:
        errors.append(
            f"{len(annotations_without_images)} annotations lack a valid/existing image file on disk."
        )
    if images_without_annotations:
        errors.append(
            f"{len(images_without_annotations)} JPEG image files lack a matching annotation record."
        )

    matched_count = sum(1 for m in mapped_pairs if m.image_exists and m.annotation.annotation_valid)
    return AnnotationMappingReport(
        mapped_pairs=mapped_pairs,
        total_disk_images=len(disk_files),
        matched_count=matched_count,
        images_without_annotations=images_without_annotations,
        annotations_without_images=annotations_without_images,
        duplicate_image_ids=dup_ids,
        errors=errors,
        warnings=warnings,
    )
