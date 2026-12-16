"""Read-only metadata loading and archive-vs-extracted integrity comparison."""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import zipfile

from Utilities.hashing import compute_bytes_sha256, compute_file_sha256


@dataclass(frozen=True)
class OriginalIntegrityReport:
    """Comparison of extracted annotation & image files against original ZIP archive members."""

    archive_annotation_member: str
    archive_annotation_bytes: int
    extracted_annotation_bytes: int
    archive_annotation_sha256: str
    extracted_annotation_sha256: str
    binary_equal: bool
    utf8_valid: bool
    archive_has_bom: bool
    extracted_has_bom: bool
    archive_line_endings: Dict[str, int]
    extracted_line_endings: Dict[str, int]
    json_parse_valid: bool
    semantic_json_equal: bool
    comparison_outcome: str
    archive_image_count: int
    matched_image_count: int
    mismatched_images: List[str] = field(default_factory=list)
    missing_extracted_images: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class RawMetadataLoadReport:
    """Parsed JSON mapping along with duplicate-key audit and file SHA-256."""

    annotation_path: Path
    annotation_sha256: str
    raw_mapping: Dict[str, Any]
    duplicate_json_keys: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _count_line_endings(raw: bytes) -> Dict[str, int]:
    crlf = raw.count(b"\r\n")
    lf_only = raw.count(b"\n") - crlf
    cr_only = raw.count(b"\r") - crlf
    return {"crlf": crlf, "lf": lf_only, "cr": cr_only}


def _stream_zip_member_sha256(zf: zipfile.ZipFile, member_name: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with zf.open(member_name, "r") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_extracted_against_archive(
    archive_path: Path,
    extracted_dataset_path: Path,
    annotation_path: Path,
    verify_images: bool = True,
) -> OriginalIntegrityReport:
    """Compare extracted annotation JSON and images directly against original ZIP members."""
    errors: List[str] = []
    warnings: List[str] = []
    ext_bytes = annotation_path.read_bytes()
    ext_sha = compute_bytes_sha256(ext_bytes)
    ext_bom = ext_bytes.startswith(b"\xef\xbb\xbf")
    ext_endings = _count_line_endings(ext_bytes)

    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            ann_members = [
                zi.filename
                for zi in zf.infolist()
                if zi.filename.endswith("module_metadata.json") and "__MACOSX" not in zi.filename
            ]
            if not ann_members:
                errors.append("No 'module_metadata.json' entry found inside ZIP archive.")
                return OriginalIntegrityReport(
                    "", 0, len(ext_bytes), "", ext_sha, False, True, False, ext_bom,
                    {}, ext_endings, False, False, "UNABLE_TO_VERIFY", 0, 0,
                    errors=errors, warnings=warnings,
                )

            ann_member = ann_members[0]
            zip_bytes = zf.read(ann_member)
            zip_sha = compute_bytes_sha256(zip_bytes)
            zip_bom = zip_bytes.startswith(b"\xef\xbb\xbf")
            zip_endings = _count_line_endings(zip_bytes)
            binary_equal = zip_bytes == ext_bytes

            utf8_valid = True
            json_valid = True
            semantic_equal = False
            try:
                zip_obj = json.loads(zip_bytes.decode("utf-8"))
                ext_obj = json.loads(ext_bytes.decode("utf-8"))
                semantic_equal = zip_obj == ext_obj
            except UnicodeDecodeError as exc:
                utf8_valid = False
                json_valid = False
                errors.append(f"UTF-8 decoding error during archive-vs-extracted check: {exc}")
            except json.JSONDecodeError as exc:
                json_valid = False
                errors.append(f"JSON parsing error during archive-vs-extracted check: {exc}")

            if binary_equal:
                outcome = "BYTE_IDENTICAL"
            elif not json_valid:
                outcome = "UNABLE_TO_VERIFY"
            elif semantic_equal:
                outcome = "SEMANTICALLY_EQUIVALENT_BYTE_DIFFERENT"
                warnings.append(
                    f"Extracted annotation ({len(ext_bytes)} B) differs at byte level from ZIP member ({len(zip_bytes)} B) "
                    "but is semantically JSON-identical."
                )
            else:
                outcome = "SEMANTICALLY_DIFFERENT"
                errors.append(
                    "Extracted module_metadata.json is semantically different from original ZIP archive member."
                )

            matched_imgs = 0
            mismatched_imgs: List[str] = []
            missing_imgs: List[str] = []
            img_members = [
                zi.filename
                for zi in zf.infolist()
                if zi.filename.lower().endswith(".jpg") and "__MACOSX" not in zi.filename
            ]
            if verify_images:
                prefix = ann_member.rsplit("module_metadata.json", 1)[0]
                for member in img_members:
                    rel = member[len(prefix):] if member.startswith(prefix) else Path(member).name
                    disk_img = (extracted_dataset_path / rel).resolve()
                    if not disk_img.is_file():
                        missing_imgs.append(rel)
                        continue
                    z_img_sha = _stream_zip_member_sha256(zf, member)
                    d_img_sha = compute_file_sha256(disk_img)
                    if z_img_sha == d_img_sha:
                        matched_imgs += 1
                    else:
                        mismatched_imgs.append(rel)
                if missing_imgs:
                    errors.append(f"{len(missing_imgs)} ZIP image members missing from extracted directory.")
                if mismatched_imgs:
                    errors.append(f"{len(mismatched_imgs)} extracted image files differ from ZIP archive.")

            return OriginalIntegrityReport(
                archive_annotation_member=ann_member,
                archive_annotation_bytes=len(zip_bytes),
                extracted_annotation_bytes=len(ext_bytes),
                archive_annotation_sha256=zip_sha,
                extracted_annotation_sha256=ext_sha,
                binary_equal=binary_equal,
                utf8_valid=utf8_valid,
                archive_has_bom=zip_bom,
                extracted_has_bom=ext_bom,
                archive_line_endings=zip_endings,
                extracted_line_endings=ext_endings,
                json_parse_valid=json_valid,
                semantic_json_equal=semantic_equal,
                comparison_outcome=outcome,
                archive_image_count=len(img_members),
                matched_image_count=matched_imgs,
                mismatched_images=mismatched_imgs,
                missing_extracted_images=missing_imgs,
                errors=errors,
                warnings=warnings,
            )
    except (zipfile.BadZipFile, OSError) as exc:
        errors.append(f"Failed archive comparison on {archive_path}: {exc}")
        return OriginalIntegrityReport(
            "", 0, len(ext_bytes), "", ext_sha, False, True, False, ext_bom,
            {}, ext_endings, False, False, "UNABLE_TO_VERIFY", 0, 0,
            errors=errors, warnings=warnings,
        )


def load_raw_metadata(annotation_path: Path) -> RawMetadataLoadReport:
    """Safely read module_metadata.json while detecting duplicate JSON keys prior to dict merge."""
    path = Path(annotation_path)
    errors: List[str] = []
    warnings: List[str] = []
    duplicate_keys: List[str] = []
    ann_sha = compute_file_sha256(path)

    def _reject_duplicate_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, val in pairs:
            if key in result:
                duplicate_keys.append(key)
            result[key] = val
        return result

    try:
        text = path.read_bytes().decode("utf-8")
        parsed = json.loads(text, object_pairs_hook=_reject_duplicate_pairs)
    except UnicodeDecodeError as exc:
        errors.append(f"Annotation file is not valid UTF-8 ({path}): {exc}")
        return RawMetadataLoadReport(path, ann_sha, {}, duplicate_keys, errors, warnings)
    except json.JSONDecodeError as exc:
        errors.append(f"Malformed JSON in annotation file ({path}): {exc}")
        return RawMetadataLoadReport(path, ann_sha, {}, duplicate_keys, errors, warnings)

    if not isinstance(parsed, dict):
        errors.append(f"Expected top-level JSON object in {path}, got {type(parsed).__name__}.")
        return RawMetadataLoadReport(path, ann_sha, {}, duplicate_keys, errors, warnings)

    if duplicate_keys:
        errors.append(f"Detected duplicate JSON keys in {path}: {sorted(set(duplicate_keys))[:10]}")

    return RawMetadataLoadReport(path, ann_sha, parsed, duplicate_keys, errors, warnings)
