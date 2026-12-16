"""Annotation schema parser and field-level validation for InfraredSolarModules."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

_REQUIRED_FIELDS = ("image_filepath", "anomaly_class")


@dataclass(frozen=True)
class ParsedAnnotationEntry:
    """Structured raw annotation entry after schema and taxonomy checks."""

    original_image_id: str
    relative_image_path: str
    original_class_name: str
    unexpected_fields: List[str]
    annotation_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class AnnotationParseSummary:
    """Aggregated result from parsing all records in module_metadata.json."""

    entries: List[ParsedAnnotationEntry]
    total_records: int
    valid_records: int
    invalid_records: int
    duplicate_filepath_refs: List[str] = field(default_factory=list)
    unexpected_fields_seen: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def parse_annotations(
    raw_mapping: Dict[str, Any],
    allowed_classes: List[str],
) -> AnnotationParseSummary:
    """Parse and validate annotation records without modifying original values."""
    allowed_set: Set[str] = set(allowed_classes)
    entries: List[ParsedAnnotationEntry] = []
    seen_filepaths: Set[str] = set()
    dup_filepaths: List[str] = []
    unexpected_all: Set[str] = set()
    global_errors: List[str] = []
    global_warnings: List[str] = []

    for key, value in raw_mapping.items():
        img_id = str(key).strip()
        rec_errors: List[str] = []
        rec_warnings: List[str] = []

        if not isinstance(key, str) or not img_id:
            rec_errors.append(f"Invalid annotation key: {key!r}.")

        if not isinstance(value, dict):
            rec_errors.append(f"Record '{img_id}' must be a JSON object, got {type(value).__name__}.")
            entries.append(ParsedAnnotationEntry(img_id, "", "", [], False, rec_errors, rec_warnings))
            continue

        unexpected = sorted(k for k in value.keys() if k not in _REQUIRED_FIELDS)
        if unexpected:
            unexpected_all.update(unexpected)
            rec_warnings.append(f"Record '{img_id}' contains unexpected fields: {unexpected}.")

        rel_path_raw = value.get("image_filepath")
        cls_raw = value.get("anomaly_class")

        if "image_filepath" not in value:
            rec_errors.append(f"Record '{img_id}' missing required field 'image_filepath'.")
            rel_path = ""
        elif not isinstance(rel_path_raw, str) or not rel_path_raw.strip():
            rec_errors.append(f"Record '{img_id}' has invalid 'image_filepath': {rel_path_raw!r}.")
            rel_path = ""
        else:
            rel_path = rel_path_raw.strip()

        if "anomaly_class" not in value:
            rec_errors.append(f"Record '{img_id}' missing required field 'anomaly_class'.")
            cls_name = ""
        elif not isinstance(cls_raw, str) or not cls_raw.strip():
            rec_errors.append(f"Record '{img_id}' has invalid 'anomaly_class': {cls_raw!r}.")
            cls_name = ""
        else:
            cls_name = cls_raw.strip()
            if cls_name not in allowed_set:
                rec_errors.append(f"Record '{img_id}' has unknown class label '{cls_name}'.")

        if rel_path:
            if rel_path in seen_filepaths:
                dup_filepaths.append(rel_path)
                rec_errors.append(f"Duplicate filepath reference '{rel_path}' on record '{img_id}'.")
            else:
                seen_filepaths.add(rel_path)

        valid = len(rec_errors) == 0
        entries.append(
            ParsedAnnotationEntry(
                original_image_id=img_id,
                relative_image_path=rel_path,
                original_class_name=cls_name,
                unexpected_fields=unexpected,
                annotation_valid=valid,
                errors=rec_errors,
                warnings=rec_warnings,
            )
        )

    valid_count = sum(1 for e in entries if e.annotation_valid)
    invalid_count = len(entries) - valid_count
    if dup_filepaths:
        global_errors.append(f"Detected {len(dup_filepaths)} duplicate filepath references in annotations.")
    if unexpected_all:
        global_warnings.append(f"Unexpected annotation fields encountered: {sorted(unexpected_all)}.")

    return AnnotationParseSummary(
        entries=entries,
        total_records=len(entries),
        valid_records=valid_count,
        invalid_records=invalid_count,
        duplicate_filepath_refs=dup_filepaths,
        unexpected_fields_seen=sorted(unexpected_all),
        errors=global_errors,
        warnings=global_warnings,
    )
