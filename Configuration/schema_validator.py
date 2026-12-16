"""Configuration loader and schema validator for the Pattern Recognition pipeline.

Phase 4.1 implements project root resolution, relative path validation,
and comprehensive validation for `dataset_acquisition` configuration blocks.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from Contracts.dataset_contracts import (
    DALFoundationConfig,
    DatasetAcquisitionConfig,
    DatasetInspectionConfig,
    DatasetLoadingConfig,
    DatasetSplittingConfig,
    DatasetVersioningConfig,
    ExactDuplicateDetectionConfig,
    ExactDuplicateResolutionConfig,
    NearDuplicateDetectionConfig,
)
from Contracts.feature_contracts import NormalizationConfig, PreprocessingConfig
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import load_yaml_dict
from Utilities.phase_guard import assert_phase_approved

_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


class ConfigurationError(ValueError):
    """Raised when configuration files are missing, malformed, or invalid."""


def resolve_project_root(project_root: Optional[Path] = None) -> Path:
    """Resolve and validate the repository root directory using pathlib."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
    resolved = root.resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise ConfigurationError(f"Resolved project root does not exist or is not a directory: {resolved}")
    return resolved


def resolve_relative_to_root(project_root: Path, raw_path: Any, field_name: str) -> Path:
    """Resolve a configured path relative to `project_root` without hardcoded absolute assumptions."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ConfigurationError(f"Configuration field '{field_name}' must be a non-empty path string.")
    candidate = Path(raw_path.strip())
    if candidate.is_absolute():
        return candidate.resolve()
    return (project_root / candidate).resolve()


def _require_mapping(parent: Dict[str, Any], key: str) -> Dict[str, Any]:
    if key not in parent or not isinstance(parent[key], dict):
        raise ConfigurationError(f"Missing or non-mapping configuration section: '{key}'.")
    return parent[key]


def _require_non_empty_str(mapping: Dict[str, Any], key: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ConfigurationError(f"Missing or invalid non-empty string field: '{key}'.")
    return val.strip()


def _require_positive_int(mapping: Dict[str, Any], key: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigurationError(f"Field '{key}' must be a positive integer, got: {val!r}.")
    return val


class ConfigurationValidator:
    """Validates YAML configuration bundles and builds typed Phase 4.1 configs."""

    REQUIRED_PHASE = "4.1"

    def load_resolution_config(self,config_path: Optional[Path] = None):
        """Validate independent resolution settings and typed prerequisites."""
        assert_phase_approved('5.7')
        from DAL.Data_Preprocessing.Resolution_Transformation.resolution_configuration import parse_resolution_config
        raw=self.load_base_config(config_path)
        try:return parse_resolution_config(raw.get('resolution_transformation'),self.load_candidate_config(config_path))
        except ValueError as exc:raise ConfigurationError(str(exc)) from exc

    def load_pipeline_integration_config(self, config_path: Optional[Path] = None) -> Dict[str, Any]:
        """Validate Phase 5.8 pipeline integration section alongside Phase 5.7 prerequisite."""
        assert_phase_approved("5.8")
        raw = self.load_base_config(config_path)
        sec = _require_mapping(raw, "pipeline_integration")
        pacc = _require_mapping(sec, "partition_access")
        if pacc.get("test", False) or not pacc.get("train", True) or not pacc.get("validation", True):
            raise ConfigurationError("Phase 5.8 prohibits test partition access and requires train+validation.")
        return dict(sec)

    def load_final_verification_config(self, config_path: Optional[Path] = None) -> Dict[str, Any]:
        """Validate Phase 5.9 final preprocessing verification settings."""
        assert_phase_approved("5.9")
        raw = self.load_base_config(config_path)
        sec = _require_mapping(raw, "final_preprocessing_verification")
        if not bool(sec.get("verify_test_set_lock", True)) or not bool(sec.get("verify_source_hashes", True)):
            raise ConfigurationError("Phase 5.9 requires strict TestSetLock and source hash verification.")
        return dict(sec)

    def load_candidate_config(self,config_path: Optional[Path] = None):
        """Validate typed, independent native candidate-mask settings."""
        assert_phase_approved('5.6')
        from DAL.Data_Preprocessing.Anomaly_Region_Extraction.candidate_configuration import parse_candidate_config
        raw=self.load_base_config(config_path)
        try:return parse_candidate_config(raw.get('candidate_regions'),self.load_background_config(config_path))
        except ValueError as exc:raise ConfigurationError(str(exc)) from exc

    def load_background_config(self, config_path: Optional[Path] = None):
        """Validate independent native background correction without altering old configurations."""
        assert_phase_approved('5.5')
        from DAL.Data_Preprocessing.Background_Correction.background_configuration import parse_background_config
        raw=self.load_base_config(config_path)
        try:
            return parse_background_config(raw.get('background_correction'),self.load_noise_reduction_config(config_path))
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

    def load_noise_reduction_config(self, config_path: Optional[Path] = None):
        """Compose Phase 5.4 settings with verified previous-stage configuration."""
        assert_phase_approved('5.4')
        from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_configuration import parse_noise_config
        raw=self.load_base_config(config_path)
        try:
            return parse_noise_config(raw.get('noise_reduction'),self.load_contrast_config(config_path))
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

    def load_contrast_config(self, config_path: Optional[Path] = None):
        """Validate Phase 5.3 while retaining the existing native source contract."""
        assert_phase_approved('5.3')
        from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_configuration import parse_contrast_config
        raw = self.load_base_config(config_path)
        try:
            return parse_contrast_config(raw.get('contrast_enhancement'), self.load_normalization_config(config_path))
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self.project_root = resolve_project_root(project_root)

    def load_base_config(self, config_path: Optional[Path] = None) -> Dict[str, Any]:
        """Load raw base YAML configuration mapping."""
        assert_phase_approved(self.REQUIRED_PHASE)
        cfg_file = (
            resolve_relative_to_root(self.project_root, str(config_path), "config_path")
            if config_path is not None
            else (self.project_root / "Configuration" / "base_config.yaml").resolve()
        )
        try:
            data = load_yaml_dict(cfg_file)
        except (FileNotFoundError, ValueError) as exc:
            raise ConfigurationError(str(exc)) from exc
        if not data:
            raise ConfigurationError(f"Configuration file is empty: {cfg_file}")
        return data

    def load_acquisition_config(self, config_path: Optional[Path] = None) -> DatasetAcquisitionConfig:
        """Load, resolve, and validate the Phase 4.1 dataset acquisition configuration."""
        assert_phase_approved(self.REQUIRED_PHASE)
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        dims = _require_mapping(acq, "expected_dimensions")

        dataset_name = _require_non_empty_str(acq, "dataset_name")
        dataset_source = _require_non_empty_str(acq, "dataset_source")
        repository_url = _require_non_empty_str(acq, "repository_url")
        if not repository_url.startswith(("http://", "https://")):
            raise ConfigurationError(f"Invalid repository_url: '{repository_url}'.")

        dataset_root = resolve_relative_to_root(self.project_root, acq.get("dataset_root_path"), "dataset_root_path")
        archive_path = resolve_relative_to_root(self.project_root, acq.get("archive_path"), "archive_path")
        extracted_path = resolve_relative_to_root(
            self.project_root, acq.get("extracted_dataset_path"), "extracted_dataset_path"
        )
        image_dir = resolve_relative_to_root(
            self.project_root, acq.get("image_directory_path"), "image_directory_path"
        )
        annotation_file = resolve_relative_to_root(
            self.project_root, acq.get("annotation_file_path"), "annotation_file_path"
        )

        expected_sha = _require_non_empty_str(acq, "expected_archive_sha256").lower()
        if not _SHA256_PATTERN.match(expected_sha):
            raise ConfigurationError(
                f"Field 'expected_archive_sha256' must be a 64-character hex string, got '{expected_sha}'."
            )

        width = _require_positive_int(dims, "width")
        height = _require_positive_int(dims, "height")
        channels = _require_positive_int(acq, "expected_channels")
        color_mode = _require_non_empty_str(acq, "color_mode").lower()
        if channels != 1 or color_mode != "grayscale":
            raise ConfigurationError(
                "Original dataset specification requires single-channel grayscale (channels=1, color_mode='grayscale')."
            )

        image_format = _require_non_empty_str(acq, "expected_image_format").upper()
        bit_depth = _require_positive_int(acq, "bit_depth")
        expected_dtype = _require_non_empty_str(acq, "expected_dtype").lower()
        if bit_depth != 8 or expected_dtype != "uint8":
            raise ConfigurationError("Dataset specification requires 8-bit uint8 pixels.")

        expected_image_count = _require_positive_int(acq, "expected_image_count")
        expected_annotation_count = _require_positive_int(acq, "expected_annotation_count")
        expected_normal_count = _require_positive_int(acq, "expected_normal_count")
        expected_anomaly_count = _require_positive_int(acq, "expected_anomaly_count")
        if expected_normal_count + expected_anomaly_count != expected_image_count:
            raise ConfigurationError(
                "expected_normal_count + expected_anomaly_count must equal expected_image_count."
            )

        expected_num_classes = _require_positive_int(acq, "expected_num_classes")
        taxonomy_raw: Any = acq.get("class_taxonomy")
        if not isinstance(taxonomy_raw, list) or not all(
            isinstance(item, str) and item.strip() for item in taxonomy_raw
        ):
            raise ConfigurationError("Field 'class_taxonomy' must be a list of non-empty class name strings.")
        taxonomy: List[str] = [item.strip() for item in taxonomy_raw]
        if len(set(taxonomy)) != len(taxonomy) or len(taxonomy) != expected_num_classes:
            raise ConfigurationError(
                f"'class_taxonomy' must contain {expected_num_classes} unique class names."
            )

        modality = _require_non_empty_str(acq, "modality")
        acquisition_provenance = _require_non_empty_str(acq, "acquisition_provenance")
        acquisition_status = _require_non_empty_str(acq, "acquisition_status")

        read_only_policy = acq.get("read_only_original_policy")
        if not isinstance(read_only_policy, bool) or not read_only_policy:
            raise ConfigurationError(
                "Field 'read_only_original_policy' must be boolean true to protect original data."
            )

        return DatasetAcquisitionConfig(
            project_root=str(self.project_root),
            dataset_name=dataset_name,
            dataset_source=dataset_source,
            repository_url=repository_url,
            dataset_root_path=str(dataset_root),
            archive_path=str(archive_path),
            extracted_dataset_path=str(extracted_path),
            image_directory_path=str(image_dir),
            annotation_file_path=str(annotation_file),
            expected_archive_sha256=expected_sha,
            expected_width=width,
            expected_height=height,
            expected_channels=channels,
            color_mode=color_mode,
            expected_image_format=image_format,
            bit_depth=bit_depth,
            expected_dtype=expected_dtype,
            expected_image_count=expected_image_count,
            expected_annotation_count=expected_annotation_count,
            expected_normal_count=expected_normal_count,
            expected_anomaly_count=expected_anomaly_count,
            expected_num_classes=expected_num_classes,
            class_taxonomy=taxonomy,
            modality=modality,
            acquisition_provenance=acquisition_provenance,
            acquisition_status=acquisition_status,
            read_only_original_policy=read_only_policy,
        )

    def load_loading_config(self, config_path: Optional[Path] = None) -> DatasetLoadingConfig:
        """Load and validate Phase 4.2 dataset loading and manifest configuration."""
        assert_phase_approved("4.2")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        load_cfg = _require_mapping(raw, "dataset_loading")

        dataset_version = _require_non_empty_str(load_cfg, "dataset_version")
        manifest_dir = resolve_relative_to_root(
            self.project_root, load_cfg.get("manifest_output_dir"), "manifest_output_dir"
        )
        label_mapping_version = _require_non_empty_str(load_cfg, "label_mapping_version")
        manifest_schema_version = _require_non_empty_str(load_cfg, "manifest_schema_version")

        verify_members = load_cfg.get("verify_archive_members", True)
        if not isinstance(verify_members, bool):
            raise ConfigurationError("Field 'verify_archive_members' must be a boolean.")
        allow_incompatible = load_cfg.get("allow_incompatible_overwrite", False)
        if not isinstance(allow_incompatible, bool):
            raise ConfigurationError("Field 'allow_incompatible_overwrite' must be a boolean.")

        expected_counts_raw = _require_mapping(load_cfg, "expected_class_counts")
        expected_counts: Dict[str, int] = {}
        for cls_name, count_val in expected_counts_raw.items():
            if not isinstance(cls_name, str) or not cls_name.strip():
                raise ConfigurationError("Expected class count keys must be non-empty strings.")
            if isinstance(count_val, bool) or not isinstance(count_val, int) or count_val < 0:
                raise ConfigurationError(f"Expected count for '{cls_name}' must be non-negative int.")
            expected_counts[cls_name.strip()] = count_val

        limitations_raw = load_cfg.get("known_limitations", [])
        if not isinstance(limitations_raw, list) or not all(isinstance(x, str) and x.strip() for x in limitations_raw):
            raise ConfigurationError("Field 'known_limitations' must be a list of non-empty strings.")
        known_limitations = [x.strip() for x in limitations_raw]

        portable_fingerprint_payload = {
            "dataset_acquisition": acq,
            "dataset_loading": load_cfg,
        }
        config_fingerprint = compute_canonical_json_sha256(portable_fingerprint_payload)

        return DatasetLoadingConfig(
            project_root=str(self.project_root),
            dataset_version=dataset_version,
            manifest_output_dir=str(manifest_dir),
            label_mapping_version=label_mapping_version,
            manifest_schema_version=manifest_schema_version,
            verify_archive_members=verify_members,
            allow_incompatible_overwrite=allow_incompatible,
            expected_class_counts=expected_counts,
            known_limitations=known_limitations,
            config_fingerprint=config_fingerprint,
        )

    def load_inspection_config(self, config_path: Optional[Path] = None) -> DatasetInspectionConfig:
        """Load and validate Phase 4.3 dataset inspection and EDA configuration."""
        assert_phase_approved("4.3")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        insp = _require_mapping(raw, "dataset_inspection")

        enabled = insp.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigurationError("Field 'dataset_inspection.enabled' must be boolean.")

        expected_version = _require_non_empty_str(insp, "expected_dataset_version")
        exp_arch_sha = _require_non_empty_str(insp, "expected_archive_sha256").lower()
        exp_ann_sha = _require_non_empty_str(insp, "expected_annotation_sha256").lower()
        exp_man_fp = _require_non_empty_str(insp, "expected_manifest_fingerprint").lower()
        for label, sha_val in [
            ("expected_archive_sha256", exp_arch_sha),
            ("expected_annotation_sha256", exp_ann_sha),
            ("expected_manifest_fingerprint", exp_man_fp),
        ]:
            if not _SHA256_PATTERN.match(sha_val):
                raise ConfigurationError(f"Field '{label}' must be a valid 64-char SHA-256 hex digest.")

        manifest_dir = resolve_relative_to_root(self.project_root, insp.get("manifest_dir"), "manifest_dir")
        output_dir = resolve_relative_to_root(
            self.project_root, insp.get("inspection_output_dir"), "inspection_output_dir"
        )

        strict_integrity = insp.get("strict_integrity_verification", True)
        gen_viz = insp.get("generate_eda_visualizations", True)
        comp_spatial = insp.get("compute_spatial_statistics", True)
        comp_order = insp.get("compute_ordering_analysis", True)
        for bname, bval in [
            ("strict_integrity_verification", strict_integrity),
            ("generate_eda_visualizations", gen_viz),
            ("compute_spatial_statistics", comp_spatial),
            ("compute_ordering_analysis", comp_order),
        ]:
            if not isinstance(bval, bool):
                raise ConfigurationError(f"Field '{bname}' must be boolean.")

        seed = insp.get("random_seed", 42)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ConfigurationError("Field 'random_seed' must be a non-negative integer.")

        thresh_raw = _require_mapping(insp, "image_quality_thresholds")
        thresholds: Dict[str, float] = {}
        for k, v in thresh_raw.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ConfigurationError(f"Quality threshold '{k}' must be numeric.")
            thresholds[str(k)] = float(v)

        pix_raw = _require_mapping(insp, "pixel_statistics")
        pct_raw = pix_raw.get("percentiles", [1, 5, 25, 50, 75, 95, 99])
        if (
            not isinstance(pct_raw, list)
            or not pct_raw
            or not all(isinstance(p, int) and not isinstance(p, bool) and 0 <= p <= 100 for p in pct_raw)
        ):
            raise ConfigurationError("Field 'pixel_statistics.percentiles' must be ints in [0, 100].")
        hist_bins = _require_positive_int(pix_raw, "histogram_bins")
        prog_interval = _require_positive_int(pix_raw, "progress_log_interval")

        viz_raw = _require_mapping(insp, "visualization_settings")
        viz_settings = {str(k): v for k, v in viz_raw.items()}

        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "dataset_inspection": insp})
        return DatasetInspectionConfig(
            project_root=str(self.project_root),
            enabled=enabled,
            expected_dataset_version=expected_version,
            expected_archive_sha256=exp_arch_sha,
            expected_annotation_sha256=exp_ann_sha,
            expected_manifest_fingerprint=exp_man_fp,
            manifest_dir=str(manifest_dir),
            inspection_output_dir=str(output_dir),
            strict_integrity_verification=strict_integrity,
            random_seed=seed,
            generate_eda_visualizations=gen_viz,
            compute_spatial_statistics=comp_spatial,
            compute_ordering_analysis=comp_order,
            quality_thresholds=thresholds,
            percentiles=list(pct_raw),
            histogram_bins=hist_bins,
            progress_log_interval=prog_interval,
            visualization_settings=viz_settings,
            config_fingerprint=cfg_fp,
        )

    def load_exact_duplicate_config(
        self, config_path: Optional[Path] = None
    ) -> ExactDuplicateDetectionConfig:
        """Load and validate Phase 4.4 exact duplicate detection config (strictly audit-only)."""
        assert_phase_approved("4.4")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        dup = _require_mapping(raw, "exact_duplicate_detection")

        for forbidden_flag in (
            "allow_sample_deletion",
            "allow_sample_exclusion",
            "allow_annotation_modification",
            "materialize_cleaned_dataset",
        ):
            val = dup.get(forbidden_flag, False)
            if not isinstance(val, bool) or val:
                raise ConfigurationError(
                    f"Phase 4.4 is audit-only; forbidden setting '{forbidden_flag}' must be boolean false."
                )

        audit_only = dup.get("audit_only", True)
        if not isinstance(audit_only, bool) or not audit_only:
            raise ConfigurationError("Field 'exact_duplicate_detection.audit_only' must be boolean true.")

        enabled = dup.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigurationError("Field 'exact_duplicate_detection.enabled' must be boolean.")

        expected_version = _require_non_empty_str(dup, "expected_dataset_version")
        in_dir = resolve_relative_to_root(self.project_root, dup.get("input_manifest_dir"), "input_manifest_dir")
        out_dir = resolve_relative_to_root(self.project_root, dup.get("output_report_dir"), "output_report_dir")

        bool_fields = (
            "enable_binary_hash_grouping",
            "enable_pixel_hash_grouping",
            "verify_exact_bytes",
            "verify_exact_pixels",
            "enable_conflict_analysis",
            "generate_visualizations",
            "strict_integrity_verification",
        )
        bvals: Dict[str, bool] = {}
        for bf in bool_fields:
            v = dup.get(bf, True)
            if not isinstance(v, bool):
                raise ConfigurationError(f"Field 'exact_duplicate_detection.{bf}' must be boolean.")
            bvals[bf] = v

        group_strat = _require_non_empty_str(dup, "group_id_strategy")
        rep_strat = _require_non_empty_str(dup, "representative_preview_strategy")
        viz_raw = _require_mapping(dup, "visualization_settings")
        viz_settings = {str(k): v for k, v in viz_raw.items()}

        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "exact_duplicate_detection": dup})
        return ExactDuplicateDetectionConfig(
            project_root=str(self.project_root),
            enabled=enabled,
            expected_dataset_version=expected_version,
            input_manifest_dir=str(in_dir),
            output_report_dir=str(out_dir),
            enable_binary_hash_grouping=bvals["enable_binary_hash_grouping"],
            enable_pixel_hash_grouping=bvals["enable_pixel_hash_grouping"],
            verify_exact_bytes=bvals["verify_exact_bytes"],
            verify_exact_pixels=bvals["verify_exact_pixels"],
            group_id_strategy=group_strat,
            representative_preview_strategy=rep_strat,
            enable_conflict_analysis=bvals["enable_conflict_analysis"],
            generate_visualizations=bvals["generate_visualizations"],
            strict_integrity_verification=bvals["strict_integrity_verification"],
            audit_only=audit_only,
            visualization_settings=viz_settings,
            config_fingerprint=cfg_fp,
        )

    def load_exact_resolution_config(
        self, config_path: Optional[Path] = None
    ) -> ExactDuplicateResolutionConfig:
        """Load and validate Phase 4.5 exact duplicate resolution & quarantine configuration."""
        assert_phase_approved("4.5")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        res = _require_mapping(raw, "exact_duplicate_resolution")

        for forbidden_flag in (
            "allow_file_deletion",
            "allow_file_movement",
            "allow_label_modification",
            "allow_automatic_relabeling",
            "enable_near_duplicate_resolution",
            "materialize_cleaned_dataset",
            "enable_dataset_splitting",
            "enable_model_conflict_resolution",
        ):
            val = res.get(forbidden_flag, False)
            if not isinstance(val, bool) or val:
                raise ConfigurationError(
                    f"Phase 4.5 forbids '{forbidden_flag}'; must be boolean false."
                )

        shared_policy = res.get("shared_benchmark_policy", True)
        if not isinstance(shared_policy, bool) or not shared_policy:
            raise ConfigurationError("Field 'exact_duplicate_resolution.shared_benchmark_policy' must be true.")
        immut = res.get("original_data_immutable", True)
        if not isinstance(immut, bool) or not immut:
            raise ConfigurationError("Field 'exact_duplicate_resolution.original_data_immutable' must be true.")

        enabled = res.get("enabled", True)
        gen_viz = res.get("generate_visualizations", True)
        strict_ver = res.get("strict_integrity_verification", True)
        for bname, bval in [
            ("enabled", enabled),
            ("generate_visualizations", gen_viz),
            ("strict_integrity_verification", strict_ver),
        ]:
            if not isinstance(bval, bool):
                raise ConfigurationError(f"Field 'exact_duplicate_resolution.{bname}' must be boolean.")

        expected_version = _require_non_empty_str(res, "expected_dataset_version")
        exp_man_fp = _require_non_empty_str(res, "expected_manifest_fingerprint").lower()
        exp_aud_fp = _require_non_empty_str(res, "expected_duplicate_audit_fingerprint").lower()
        for k, sha in [
            ("expected_manifest_fingerprint", exp_man_fp),
            ("expected_duplicate_audit_fingerprint", exp_aud_fp),
        ]:
            if not _SHA256_PATTERN.match(sha):
                raise ConfigurationError(f"Field '{k}' must be a valid 64-character hex digest.")

        in_man = resolve_relative_to_root(self.project_root, res.get("input_manifest_dir"), "input_manifest_dir")
        in_aud = resolve_relative_to_root(
            self.project_root, res.get("input_duplicate_audit_dir"), "input_duplicate_audit_dir"
        )
        out_dec = resolve_relative_to_root(self.project_root, res.get("output_decision_dir"), "output_decision_dir")

        policy_ver = _require_non_empty_str(res, "policy_version")
        rep_strat = _require_non_empty_str(res, "same_class_representative_strategy")
        if rep_strat != "lowest_original_numeric_image_id":
            raise ConfigurationError(
                f"Unsupported same_class_representative_strategy: '{rep_strat}'."
            )
        allowed_quarantine = {
            "exclude_all_to_ambiguity_manifest",
            "exclude_all_group_members_shared_benchmark",
        }
        cc_policy = _require_non_empty_str(res, "cross_class_quarantine_policy")
        cb_policy = _require_non_empty_str(res, "cross_binary_quarantine_policy")
        if cc_policy not in allowed_quarantine:
            raise ConfigurationError(f"Unsupported cross_class_quarantine_policy: '{cc_policy}'.")
        if cb_policy not in allowed_quarantine:
            raise ConfigurationError(f"Unsupported cross_binary_quarantine_policy: '{cb_policy}'.")
        viz_raw = _require_mapping(res, "visualization_settings")
        viz_settings = {str(k): v for k, v in viz_raw.items()}

        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "exact_duplicate_resolution": res})
        return ExactDuplicateResolutionConfig(
            project_root=str(self.project_root),
            enabled=enabled,
            expected_dataset_version=expected_version,
            expected_manifest_fingerprint=exp_man_fp,
            expected_duplicate_audit_fingerprint=exp_aud_fp,
            input_manifest_dir=str(in_man),
            input_duplicate_audit_dir=str(in_aud),
            output_decision_dir=str(out_dec),
            policy_version=policy_ver,
            same_class_representative_strategy=rep_strat,
            cross_class_quarantine_policy=cc_policy,
            cross_binary_quarantine_policy=cb_policy,
            shared_benchmark_policy=shared_policy,
            original_data_immutable=immut,
            generate_visualizations=gen_viz,
            strict_integrity_verification=strict_ver,
            visualization_settings=viz_settings,
            config_fingerprint=cfg_fp,
        )

    def load_near_duplicate_config(
        self, config_path: Optional[Path] = None
    ) -> NearDuplicateDetectionConfig:
        """Load and validate Phase 4.6 near-duplicate audit and grouping configuration."""
        assert_phase_approved("4.6")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        near = _require_mapping(raw, "near_duplicate_detection")

        for forbidden_flag in (
            "allow_file_deletion",
            "allow_file_movement",
            "allow_sample_exclusion",
            "allow_label_modification",
            "allow_automatic_relabeling",
            "materialize_cleaned_dataset",
            "enable_dataset_splitting",
            "enable_model_conflict_resolution",
            "enable_training_or_inference",
        ):
            val = near.get(forbidden_flag, False)
            if not isinstance(val, bool) or val:
                raise ConfigurationError(
                    f"Phase 4.6 forbids '{forbidden_flag}'; must be boolean false."
                )

        bvals: Dict[str, bool] = {}
        for bname, default in (
            ("enabled", True),
            ("enable_transformation_audit", True),
            ("enable_threshold_sensitivity", True),
            ("generate_visualizations", True),
            ("strict_integrity_verification", True),
        ):
            val = near.get(bname, default)
            if not isinstance(val, bool):
                raise ConfigurationError(f"Field 'near_duplicate_detection.{bname}' must be boolean.")
            bvals[bname] = val

        pop_mode = _require_non_empty_str(near, "population_mode")
        if pop_mode not in {"dual_original_and_eligible", "eligible_only", "original_only"}:
            raise ConfigurationError(f"Unsupported population_mode: '{pop_mode}'.")

        expected_version = _require_non_empty_str(near, "expected_dataset_version")
        exp_man_fp = _require_non_empty_str(near, "expected_manifest_fingerprint").lower()
        exp_dup_fp = _require_non_empty_str(near, "expected_duplicate_audit_fingerprint").lower()
        exp_pol_fp = _require_non_empty_str(near, "expected_cleaning_policy_fingerprint").lower()
        for label, sha in (
            ("expected_manifest_fingerprint", exp_man_fp),
            ("expected_duplicate_audit_fingerprint", exp_dup_fp),
            ("expected_cleaning_policy_fingerprint", exp_pol_fp),
        ):
            if not _SHA256_PATTERN.match(sha):
                raise ConfigurationError(f"Field '{label}' must be a valid 64-character hex digest.")

        in_man = resolve_relative_to_root(self.project_root, near.get("input_manifest_dir"), "input_manifest_dir")
        in_exact = resolve_relative_to_root(self.project_root, near.get("input_exact_audit_dir"), "input_exact_audit_dir")
        in_clean = resolve_relative_to_root(
            self.project_root, near.get("input_cleaning_decision_dir"), "input_cleaning_decision_dir"
        )
        out_audit = resolve_relative_to_root(self.project_root, near.get("output_audit_dir"), "output_audit_dir")

        search_method = _require_non_empty_str(near, "search_method")
        if search_method not in {"exhaustive_blocked_float64_gemm", "exhaustive_blocked_float32_verified"}:
            raise ConfigurationError(f"Unsupported search_method: '{search_method}'.")

        block_size = _require_positive_int(near, "block_size")
        mem_budget = _require_positive_int(near, "memory_budget_mb")
        win_size = _require_positive_int(near, "ssim_window_size")
        if win_size % 2 == 0 or win_size < 3:
            raise ConfigurationError(f"Field 'ssim_window_size' must be an odd integer >= 3, got {win_size}.")
        data_range = _require_positive_int(near, "ssim_data_range")
        hash_size = _require_positive_int(near, "perceptual_hash_size")
        seed = near.get("random_seed", 42)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ConfigurationError("Field 'random_seed' must be a non-negative integer.")

        def _req_float_list(k: str) -> List[float]:
            raw_list = near.get(k)
            if not isinstance(raw_list, list) or not raw_list:
                raise ConfigurationError(f"Field '{k}' must be a non-empty numeric list.")
            out_f: List[float] = []
            for item in raw_list:
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise ConfigurationError(f"Non-numeric element {item!r} in '{k}'.")
                out_f.append(float(item))
            return sorted(out_f)

        rmse_thresholds = _req_float_list("rmse_thresholds")
        ssim_thresholds = _req_float_list("ssim_thresholds")

        phash_raw = near.get("phash_thresholds")
        if (
            not isinstance(phash_raw, list)
            or not phash_raw
            or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in phash_raw)
        ):
            raise ConfigurationError("Field 'phash_thresholds' must be a non-empty list of non-negative ints.")
        phash_thresholds = sorted(phash_raw)

        def _req_num(k: str) -> float:
            v = near.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ConfigurationError(f"Field '{k}' must be numeric.")
            return float(v)

        max_rmse = _req_num("max_rmse_threshold")
        t1_rmse = _req_num("tier1_max_rmse")
        t1_ssim = _req_num("tier1_min_ssim")
        t2_rmse = _req_num("tier2_max_rmse")
        t2_ssim = _req_num("tier2_min_ssim")
        tr_rmse = _req_num("transform_rmse_threshold")
        t1_h = near.get("tier1_max_hash_dist")
        t2_h = near.get("tier2_max_hash_dist")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (t1_h, t2_h)):
            raise ConfigurationError("Tier hash distance thresholds must be non-negative integers.")
        if t1_rmse > t2_rmse or t2_rmse > max_rmse:
            raise ConfigurationError("Threshold ordering violated: require tier1_max_rmse <= tier2_max_rmse <= max_rmse_threshold.")

        grp_ver = _require_non_empty_str(near, "grouping_policy_version")
        prim_pol = _require_non_empty_str(near, "primary_grouping_policy_name")
        gid_strat = _require_non_empty_str(near, "group_id_strategy")
        device = _require_non_empty_str(near, "execution_device")
        viz_raw = _require_mapping(near, "visualization_settings")
        viz_settings = {str(k): v for k, v in viz_raw.items()}

        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "near_duplicate_detection": near})
        return NearDuplicateDetectionConfig(
            project_root=str(self.project_root),
            enabled=bvals["enabled"],
            population_mode=pop_mode,
            expected_dataset_version=expected_version,
            expected_manifest_fingerprint=exp_man_fp,
            expected_duplicate_audit_fingerprint=exp_dup_fp,
            expected_cleaning_policy_fingerprint=exp_pol_fp,
            input_manifest_dir=str(in_man),
            input_exact_audit_dir=str(in_exact),
            input_cleaning_decision_dir=str(in_clean),
            output_audit_dir=str(out_audit),
            search_method=search_method,
            block_size=block_size,
            memory_budget_mb=mem_budget,
            max_rmse_threshold=max_rmse,
            rmse_thresholds=rmse_thresholds,
            ssim_thresholds=ssim_thresholds,
            ssim_window_size=win_size,
            ssim_data_range=data_range,
            phash_thresholds=phash_thresholds,
            perceptual_hash_size=hash_size,
            tier1_max_rmse=t1_rmse,
            tier1_min_ssim=t1_ssim,
            tier1_max_hash_dist=int(t1_h),
            tier2_max_rmse=t2_rmse,
            tier2_min_ssim=t2_ssim,
            tier2_max_hash_dist=int(t2_h),
            enable_transformation_audit=bvals["enable_transformation_audit"],
            transform_rmse_threshold=tr_rmse,
            enable_threshold_sensitivity=bvals["enable_threshold_sensitivity"],
            grouping_policy_version=grp_ver,
            primary_grouping_policy_name=prim_pol,
            group_id_strategy=gid_strat,
            execution_device=device,
            random_seed=seed,
            generate_visualizations=bvals["generate_visualizations"],
            strict_integrity_verification=bvals["strict_integrity_verification"],
            visualization_settings=viz_settings,
            config_fingerprint=cfg_fp,
        )

    def load_dataset_versioning_config(
        self, config_path: Optional[Path] = None
    ) -> DatasetVersioningConfig:
        """Load and validate Phase 4.7 immutable dataset versioning configuration."""
        assert_phase_approved("4.7")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        ver = _require_mapping(raw, "dataset_versioning")

        for forbidden_flag in (
            "allow_physical_image_copying",
            "allow_file_deletion",
            "allow_label_modification",
            "allow_additional_exclusions",
            "allow_dataset_splitting",
        ):
            val = ver.get(forbidden_flag, False)
            if not isinstance(val, bool) or val:
                raise ConfigurationError(
                    f"Phase 4.7 forbids '{forbidden_flag}'; must be boolean false."
                )

        enabled = ver.get("enabled", True)
        strict_ver = ver.get("strict_integrity_verification", True)
        allow_incompat = ver.get("allow_incompatible_overwrite", False)
        for bname, bval in (
            ("enabled", enabled),
            ("strict_integrity_verification", strict_ver),
            ("allow_incompatible_overwrite", allow_incompat),
        ):
            if not isinstance(bval, bool):
                raise ConfigurationError(f"Field 'dataset_versioning.{bname}' must be boolean.")

        src_ver = _require_non_empty_str(ver, "source_dataset_version")
        tgt_ver = _require_non_empty_str(ver, "target_dataset_version")
        src_man = resolve_relative_to_root(self.project_root, ver.get("source_manifest_dir"), "source_manifest_dir")
        src_ex = resolve_relative_to_root(self.project_root, ver.get("source_exact_audit_dir"), "source_exact_audit_dir")
        src_cln = resolve_relative_to_root(
            self.project_root, ver.get("source_cleaning_decision_dir"), "source_cleaning_decision_dir"
        )
        src_nr = resolve_relative_to_root(self.project_root, ver.get("source_near_audit_dir"), "source_near_audit_dir")
        out_ver = resolve_relative_to_root(self.project_root, ver.get("output_version_dir"), "output_version_dir")
        reg_p = resolve_relative_to_root(self.project_root, ver.get("registry_path"), "registry_path")

        fps: Dict[str, str] = {}
        for k in (
            "expected_manifest_fingerprint",
            "expected_exact_audit_fingerprint",
            "expected_cleaning_policy_fingerprint",
            "expected_near_audit_fingerprint",
            "expected_candidate_grouping_fingerprint",
        ):
            val = _require_non_empty_str(ver, k).lower()
            if not _SHA256_PATTERN.match(val):
                raise ConfigurationError(f"Field 'dataset_versioning.{k}' must be 64-char SHA-256 hex.")
            fps[k] = val

        pol_name = _require_non_empty_str(ver, "approved_grouping_policy_name")
        if pol_name != "conservative_multisignal_v1":
            raise ConfigurationError(
                f"Phase 4.7 requires approved_grouping_policy_name='conservative_multisignal_v1', got '{pol_name}'."
            )
        pol_ver = _require_non_empty_str(ver, "grouping_policy_version")

        exp_elig = _require_positive_int(ver, "expected_eligible_count")
        exp_excl = ver.get("expected_excluded_count")
        exp_edges = ver.get("expected_accepted_edge_count")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (exp_excl, exp_edges)):
            raise ConfigurationError("Expected excluded & accepted edge counts must be non-negative ints.")

        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "dataset_versioning": ver})
        return DatasetVersioningConfig(
            project_root=str(self.project_root),
            enabled=enabled,
            source_dataset_version=src_ver,
            target_dataset_version=tgt_ver,
            source_manifest_dir=str(src_man),
            source_exact_audit_dir=str(src_ex),
            source_cleaning_decision_dir=str(src_cln),
            source_near_audit_dir=str(src_nr),
            output_version_dir=str(out_ver),
            registry_path=str(reg_p),
            expected_manifest_fingerprint=fps["expected_manifest_fingerprint"],
            expected_exact_audit_fingerprint=fps["expected_exact_audit_fingerprint"],
            expected_cleaning_policy_fingerprint=fps["expected_cleaning_policy_fingerprint"],
            expected_near_audit_fingerprint=fps["expected_near_audit_fingerprint"],
            expected_candidate_grouping_fingerprint=fps["expected_candidate_grouping_fingerprint"],
            approved_grouping_policy_name=pol_name,
            grouping_policy_version=pol_ver,
            expected_eligible_count=exp_elig,
            expected_excluded_count=int(exp_excl),
            expected_accepted_edge_count=int(exp_edges),
            strict_integrity_verification=strict_ver,
            allow_incompatible_overwrite=allow_incompat,
            config_fingerprint=cfg_fp,
        )

    def load_dataset_splitting_config(
        self, config_path: Optional[Path] = None
    ) -> DatasetSplittingConfig:
        """Load and validate Phase 4.8 leakage-aware splitting configuration."""
        assert_phase_approved("4.8")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        spl = _require_mapping(raw, "dataset_splitting")

        for forbidden_flag in ("allow_physical_image_copying", "allow_preprocessing", "allow_training"):
            val = spl.get(forbidden_flag, False)
            if not isinstance(val, bool) or val:
                raise ConfigurationError(f"Phase 4.8 forbids '{forbidden_flag}'; must be boolean false.")

        bvals: Dict[str, bool] = {}
        for bname, default in (
            ("enabled", True),
            ("cv_enabled", True),
            ("cv_shuffle", True),
            ("enforce_test_set_lock", True),
            ("generate_visualizations", True),
            ("strict_integrity_verification", True),
            ("allow_incompatible_overwrite", False),
        ):
            val = spl.get(bname, default)
            if not isinstance(val, bool):
                raise ConfigurationError(f"Field 'dataset_splitting.{bname}' must be boolean.")
            bvals[bname] = val
        if not bvals["enforce_test_set_lock"]:
            raise ConfigurationError("Phase 4.8 requires enforce_test_set_lock=true.")

        split_ver = _require_non_empty_str(spl, "split_version")
        src_ver = _require_non_empty_str(spl, "source_dataset_version")
        src_dir = resolve_relative_to_root(self.project_root, spl.get("source_version_dir"), "source_version_dir")
        out_root = resolve_relative_to_root(self.project_root, spl.get("output_splits_root"), "output_splits_root")
        out_dir = resolve_relative_to_root(self.project_root, spl.get("output_split_dir"), "output_split_dir")

        exp_vfp = _require_non_empty_str(spl, "expected_dataset_version_fingerprint").lower()
        if exp_vfp != "verify_from_registry" and not _SHA256_PATTERN.match(exp_vfp):
            raise ConfigurationError(
                "expected_dataset_version_fingerprint must be 64-char hex or 'verify_from_registry'."
            )

        pol_name = _require_non_empty_str(spl, "approved_grouping_policy_name")
        tr_r = float(spl.get("train_ratio", 0.70))
        va_r = float(spl.get("validation_ratio", 0.15))
        te_r = float(spl.get("test_ratio", 0.15))
        if abs((tr_r + va_r + te_r) - 1.0) > 1e-6 or min(tr_r, va_r, te_r) <= 0.0:
            raise ConfigurationError(f"Split ratios must be positive and sum to 1.0, got {(tr_r, va_r, te_r)}.")
        tol = float(spl.get("stratification_tolerance", 0.015))
        if tol <= 0.0:
            raise ConfigurationError("stratification_tolerance must be positive.")

        seed = spl.get("random_seed", 42)
        cv_seed = spl.get("cv_random_seed", 42)
        if any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in (seed, cv_seed)):
            raise ConfigurationError("random_seed and cv_random_seed must be non-negative ints.")
        cv_n = _require_positive_int(spl, "cv_n_splits")
        if cv_n < 2:
            raise ConfigurationError("cv_n_splits must be >= 2.")

        viz_raw = _require_mapping(spl, "visualization_settings")
        viz_settings = {str(k): v for k, v in viz_raw.items()}
        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "dataset_splitting": spl})

        return DatasetSplittingConfig(
            project_root=str(self.project_root),
            enabled=bvals["enabled"],
            split_version=split_ver,
            source_dataset_version=src_ver,
            source_version_dir=str(src_dir),
            output_splits_root=str(out_root),
            output_split_dir=str(out_dir),
            expected_dataset_version_fingerprint=exp_vfp,
            approved_grouping_policy_name=pol_name,
            train_ratio=tr_r,
            validation_ratio=va_r,
            test_ratio=te_r,
            stratification_tolerance=tol,
            random_seed=int(seed),
            cv_enabled=bvals["cv_enabled"],
            cv_n_splits=cv_n,
            cv_shuffle=bvals["cv_shuffle"],
            cv_random_seed=int(cv_seed),
            enforce_test_set_lock=bvals["enforce_test_set_lock"],
            generate_visualizations=bvals["generate_visualizations"],
            strict_integrity_verification=bvals["strict_integrity_verification"],
            allow_incompatible_overwrite=bvals["allow_incompatible_overwrite"],
            visualization_settings=viz_settings,
            config_fingerprint=cfg_fp,
        )

    def load_dal_foundation_config(
        self, config_path: Optional[Path] = None
    ) -> DALFoundationConfig:
        """Load and validate Phase 4.9 complete DAL foundation verification config."""
        assert_phase_approved("4.9")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        fnd = _require_mapping(raw, "dal_foundation")

        for forbidden_flag in ("allow_preprocessing", "allow_feature_extraction", "allow_model_training"):
            val = fnd.get(forbidden_flag, False)
            if not isinstance(val, bool) or val:
                raise ConfigurationError(f"Phase 4.9 forbids '{forbidden_flag}'; must be boolean false.")

        bvals: Dict[str, bool] = {}
        for bname, default in (
            ("enabled", True),
            ("reuse_verified_artifacts", True),
            ("verify_environment", True),
            ("strict_integrity_verification", True),
        ):
            val = fnd.get(bname, default)
            if not isinstance(val, bool):
                raise ConfigurationError(f"Field 'dal_foundation.{bname}' must be boolean.")
            bvals[bname] = val

        out_dir = resolve_relative_to_root(
            self.project_root, fnd.get("output_verification_dir"), "output_verification_dir"
        )
        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "dal_foundation": fnd})
        return DALFoundationConfig(
            project_root=str(self.project_root),
            enabled=bvals["enabled"],
            reuse_verified_artifacts=bvals["reuse_verified_artifacts"],
            verify_environment=bvals["verify_environment"],
            output_verification_dir=str(out_dir),
            strict_integrity_verification=bvals["strict_integrity_verification"],
            config_fingerprint=cfg_fp,
        )

    def load_preprocessing_config(
        self, config_path: Optional[Path] = None
    ) -> PreprocessingConfig:
        """Load and validate Phase 5.1 preprocessing configuration enforcing P0 baseline and locks."""
        assert_phase_approved("5.1")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        pre = _require_mapping(raw, "preprocessing")

        enabled = pre.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigurationError("Field 'preprocessing.enabled' must be boolean.")

        active_pipeline = _require_non_empty_str(pre, "active_pipeline")
        if active_pipeline != "P0":
            raise ConfigurationError(
                f"Only pipeline 'P0' is authorized in Phase 5.1; got '{active_pipeline}'."
            )

        ds_ver = _require_non_empty_str(pre, "dataset_version")
        sp_ver = _require_non_empty_str(pre, "split_version")

        src_vdir = resolve_relative_to_root(self.project_root, pre.get("source_version_dir"), "source_version_dir")
        src_sdir = resolve_relative_to_root(self.project_root, pre.get("source_split_dir"), "source_split_dir")
        src_cvdir = resolve_relative_to_root(self.project_root, pre.get("source_cv_dir"), "source_cv_dir")
        out_root = resolve_relative_to_root(self.project_root, pre.get("output_preprocessing_root"), "output_preprocessing_root")
        out_pdir = resolve_relative_to_root(self.project_root, pre.get("output_pipeline_dir"), "output_pipeline_dir")
        pipelines_cfg = resolve_relative_to_root(self.project_root, pre.get("pipelines_config_path"), "pipelines_config_path")

        exp_vfp = _require_non_empty_str(pre, "expected_dataset_version_fingerprint").lower()
        exp_sfp = _require_non_empty_str(pre, "expected_split_fingerprint").lower()
        exp_cvfp = _require_non_empty_str(pre, "expected_cv_fingerprint").lower()
        exp_ffp = _require_non_empty_str(pre, "expected_foundation_fingerprint").lower()
        for label, fp in (
            ("expected_dataset_version_fingerprint", exp_vfp),
            ("expected_split_fingerprint", exp_sfp),
            ("expected_cv_fingerprint", exp_cvfp),
            ("expected_foundation_fingerprint", exp_ffp),
        ):
            if not _SHA256_PATTERN.match(fp):
                raise ConfigurationError(f"Invalid SHA-256 hex format in 'preprocessing.{label}'.")

        inp = _require_mapping(pre, "input")
        in_w = _require_positive_int(inp, "width")
        in_h = _require_positive_int(inp, "height")
        in_c = _require_positive_int(inp, "channels")
        in_dtype = _require_non_empty_str(inp, "dtype")
        if (in_w, in_h, in_c, in_dtype) != (24, 40, 1, "uint8"):
            raise ConfigurationError(
                f"Phase 5.1 requires native input (w=24, h=40, c=1, dtype=uint8); got {(in_w, in_h, in_c, in_dtype)}."
            )

        raw_blk = _require_mapping(pre, "raw_baseline")
        rb_enabled = raw_blk.get("enabled", True)
        if not isinstance(rb_enabled, bool) or not rb_enabled:
            raise ConfigurationError("'preprocessing.raw_baseline.enabled' must be true in Phase 5.1.")
        out_dtype = _require_non_empty_str(raw_blk, "output_dtype")
        if out_dtype not in ("uint8", "float32"):
            raise ConfigurationError("'preprocessing.raw_baseline.output_dtype' must be 'float32' or 'uint8'.")
        for bfield in ("preserve_pixel_values", "preserve_resolution", "preserve_channels"):
            if raw_blk.get(bfield) is not True:
                raise ConfigurationError(f"'preprocessing.raw_baseline.{bfield}' must be true.")

        # Locked future preprocessing sections must remain explicitly disabled
        for locked_sec in (
            "normalization",
            "contrast_enhancement",
            "noise_reduction",
            "background_correction",
            "anomaly_region_extraction",
            "resizing",
            "augmentation",
        ):
            sec = _require_mapping(pre, locked_sec)
            val = sec.get("enabled", False)
            if not isinstance(val, bool) or val:
                raise ConfigurationError(
                    f"Phase 5.1 locks '{locked_sec}'; 'preprocessing.{locked_sec}.enabled' must be false."
                )

        pacc = _require_mapping(pre, "partition_access")
        tr_acc = pacc.get("train", True)
        va_acc = pacc.get("validation", True)
        te_acc = pacc.get("test", False)
        if not isinstance(tr_acc, bool) or not isinstance(va_acc, bool) or not isinstance(te_acc, bool):
            raise ConfigurationError("Fields under 'preprocessing.partition_access' must be booleans.")
        if te_acc:
            raise ConfigurationError(
                "Held-out test set preprocessing access is prohibited in Phase 5.1 ('partition_access.test' must be false)."
            )

        bvals: Dict[str, bool] = {}
        for bname, default, must_be_true in (
            ("enforce_test_set_lock", True, True),
            ("generate_visualizations", True, False),
            ("strict_integrity_verification", True, True),
            ("allow_incompatible_overwrite", False, False),
        ):
            val = pre.get(bname, default)
            if not isinstance(val, bool):
                raise ConfigurationError(f"Field 'preprocessing.{bname}' must be boolean.")
            if must_be_true and not val:
                raise ConfigurationError(f"Field 'preprocessing.{bname}' must be true.")
            bvals[bname] = val

        viz_raw = _require_mapping(pre, "visualization_settings")
        viz_settings = {str(k): v for k, v in viz_raw.items()}
        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "preprocessing": pre})

        return PreprocessingConfig(
            project_root=str(self.project_root),
            enabled=enabled,
            active_pipeline=active_pipeline,
            dataset_version=ds_ver,
            split_version=sp_ver,
            source_version_dir=str(src_vdir),
            source_split_dir=str(src_sdir),
            source_cv_dir=str(src_cvdir),
            output_preprocessing_root=str(out_root),
            output_pipeline_dir=str(out_pdir),
            pipelines_config_path=str(pipelines_cfg),
            expected_dataset_version_fingerprint=exp_vfp,
            expected_split_fingerprint=exp_sfp,
            expected_cv_fingerprint=exp_cvfp,
            expected_foundation_fingerprint=exp_ffp,
            input_width=in_w,
            input_height=in_h,
            input_channels=in_c,
            input_dtype=in_dtype,
            raw_baseline_enabled=rb_enabled,
            output_dtype=out_dtype,
            preserve_pixel_values=True,
            preserve_resolution=True,
            preserve_channels=True,
            train_partition_enabled=tr_acc,
            validation_partition_enabled=va_acc,
            test_partition_enabled=False,
            enforce_test_set_lock=bvals["enforce_test_set_lock"],
            generate_visualizations=bvals["generate_visualizations"],
            strict_integrity_verification=bvals["strict_integrity_verification"],
            allow_incompatible_overwrite=bvals["allow_incompatible_overwrite"],
            visualization_settings=viz_settings,
            config_fingerprint=cfg_fp,
        )

    def load_normalization_config(
        self, config_path: Optional[Path] = None
    ) -> NormalizationConfig:
        """Load and validate Phase 5.2 independent N1-N7 normalization configuration."""
        assert_phase_approved("5.2")
        raw = self.load_base_config(config_path=config_path)
        acq = _require_mapping(raw, "dataset_acquisition")
        nrm = _require_mapping(raw, "normalization")

        if nrm.get('enabled') is not True:
            raise ConfigurationError('Phase 5.2 normalization must be enabled for execution.')

        enabled = nrm.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ConfigurationError("Field 'normalization.enabled' must be boolean.")

        ds_ver = _require_non_empty_str(nrm, "dataset_version")
        sp_ver = _require_non_empty_str(nrm, "split_version")

        src_vdir = resolve_relative_to_root(self.project_root, nrm.get("source_version_dir"), "source_version_dir")
        src_sdir = resolve_relative_to_root(self.project_root, nrm.get("source_split_dir"), "source_split_dir")
        src_cvdir = resolve_relative_to_root(self.project_root, nrm.get("source_cv_dir"), "source_cv_dir")
        src_bdir = resolve_relative_to_root(self.project_root, nrm.get("source_baseline_dir"), "source_baseline_dir")
        out_root = resolve_relative_to_root(self.project_root, nrm.get("output_preprocessing_root"), "output_preprocessing_root")
        cmp_dir = resolve_relative_to_root(self.project_root, nrm.get("comparison_output_dir"), "comparison_output_dir")
        pipes_cfg = resolve_relative_to_root(self.project_root, nrm.get("pipelines_config_path"), "pipelines_config_path")

        fps: Dict[str, str] = {}
        for k in (
            "expected_dataset_version_fingerprint",
            "expected_split_fingerprint",
            "expected_cv_fingerprint",
            "expected_foundation_fingerprint",
            "expected_p0_pipeline_fingerprint",
            "expected_p0_preprocessing_fingerprint",
        ):
            val = _require_non_empty_str(nrm, k).lower()
            if not _SHA256_PATTERN.match(val):
                raise ConfigurationError(f"Invalid SHA-256 hex format in 'normalization.{k}'.")
            fps[k] = val

        allowed_n = (
            "N1_fixed_scale",
            "N2_image_minmax",
            "N3_image_zscore",
            "N4_global_zscore",
            "N5_global_robust",
            "N6_global_percentile",
            "N7_image_percentile",
        )
        raw_pipes = nrm.get("active_pipelines")
        if not isinstance(raw_pipes, list) or not raw_pipes:
            raise ConfigurationError("Field 'normalization.active_pipelines' must be a non-empty list.")
        active_pipes: List[str] = []
        for p in raw_pipes:
            ps = str(p).strip()
            if ps not in allowed_n:
                raise ConfigurationError(
                    f"Unauthorized/unknown normalization pipeline '{ps}'; allowed Phase 5.2 pipelines: {allowed_n}."
                )
            if ps not in active_pipes:
                active_pipes.append(ps)

        inp = _require_mapping(nrm, "input")
        in_w = _require_positive_int(inp, "width")
        in_h = _require_positive_int(inp, "height")
        in_c = _require_positive_int(inp, "channels")
        in_dtype = _require_non_empty_str(inp, "dtype")
        if (in_w, in_h, in_c, in_dtype) != (24, 40, 1, "uint8"):
            raise ConfigurationError(
                f"Phase 5.2 requires native input (24, 40, 1, uint8); got {(in_w, in_h, in_c, in_dtype)}."
            )

        out_dtype = _require_non_empty_str(nrm, "output_dtype")
        if out_dtype != "float32":
            raise ConfigurationError("'normalization.output_dtype' must be 'float32'.")

        divisor = float(nrm.get("fixed_scale_divisor", 255.0))
        eps = float(nrm.get("epsilon", 1e-8))
        if divisor != 255.0 or not (0.0 < eps < 1.0):
            raise ConfigurationError("fixed_scale_divisor must be 255.0 and epsilon finite in (0, 1).")

        std_ddof = nrm.get("std_ddof", 0)
        if isinstance(std_ddof, bool) or std_ddof != 0:
            raise ConfigurationError("'normalization.std_ddof' must be 0 (population standard deviation).")

        p_low = float(nrm.get("percentile_low", 2.0))
        p_high = float(nrm.get("percentile_high", 98.0))
        if not (0.0 <= p_low < p_high <= 100.0):
            raise ConfigurationError(f"Percentile bounds must satisfy 0 <= p_low < p_high <= 100; got [{p_low}, {p_high}].")

        q_interp = _require_non_empty_str(nrm, "quantile_interpolation")
        if q_interp not in ("linear", "lower", "higher", "midpoint", "nearest"):
            raise ConfigurationError(f"Unsupported quantile_interpolation '{q_interp}'.")

        c_policy = _require_non_empty_str(nrm, "constant_image_policy")
        if c_policy not in ("zero",):
            raise ConfigurationError(f"Unsupported constant_image_policy '{c_policy}'; expected 'zero'.")

        for locked_sec in (
            "contrast_enhancement",
            "noise_reduction",
            "background_correction",
            "anomaly_region_extraction",
            "resizing",
            "augmentation",
        ):
            sec = _require_mapping(nrm, locked_sec)
            val = sec.get("enabled", False)
            if not isinstance(val, bool) or val:
                raise ConfigurationError(
                    f"Phase 5.2 locks '{locked_sec}'; 'normalization.{locked_sec}.enabled' must be false."
                )

        pacc = _require_mapping(nrm, "partition_access")
        tr_acc = pacc.get("train", True)
        va_acc = pacc.get("validation", True)
        te_acc = pacc.get("test", False)
        if not isinstance(tr_acc, bool) or not isinstance(va_acc, bool) or not isinstance(te_acc, bool):
            raise ConfigurationError("Fields under 'normalization.partition_access' must be booleans.")
        if te_acc:
            raise ConfigurationError("Held-out test set normalization access is prohibited ('partition_access.test' must be false).")
        if not tr_acc or not va_acc:
            raise ConfigurationError('Phase 5.2 requires both authorized train and validation populations.')

        bvals: Dict[str, bool] = {}
        for bname, default, must_be_true in (
            ("fit_cv_fold_states", True, True),
            ("enforce_test_set_lock", True, True),
            ("generate_visualizations", True, False),
            ("strict_integrity_verification", True, True),
            ("allow_incompatible_overwrite", False, False),
        ):
            val = nrm.get(bname, default)
            if not isinstance(val, bool):
                raise ConfigurationError(f"Field 'normalization.{bname}' must be boolean.")
            if must_be_true and not val:
                raise ConfigurationError(f"Field 'normalization.{bname}' must be true.")
            bvals[bname] = val

        viz_raw = _require_mapping(nrm, "visualization_settings")
        viz_settings = {str(k): v for k, v in viz_raw.items()}
        cfg_fp = compute_canonical_json_sha256({"dataset_acquisition": acq, "normalization": nrm})

        return NormalizationConfig(
            project_root=str(self.project_root),
            enabled=enabled,
            dataset_version=ds_ver,
            split_version=sp_ver,
            source_version_dir=str(src_vdir),
            source_split_dir=str(src_sdir),
            source_cv_dir=str(src_cvdir),
            source_baseline_dir=str(src_bdir),
            output_preprocessing_root=str(out_root),
            comparison_output_dir=str(cmp_dir),
            pipelines_config_path=str(pipes_cfg),
            expected_dataset_version_fingerprint=fps["expected_dataset_version_fingerprint"],
            expected_split_fingerprint=fps["expected_split_fingerprint"],
            expected_cv_fingerprint=fps["expected_cv_fingerprint"],
            expected_foundation_fingerprint=fps["expected_foundation_fingerprint"],
            expected_p0_pipeline_fingerprint=fps["expected_p0_pipeline_fingerprint"],
            expected_p0_preprocessing_fingerprint=fps["expected_p0_preprocessing_fingerprint"],
            active_pipelines=active_pipes,
            input_width=in_w,
            input_height=in_h,
            input_channels=in_c,
            input_dtype=in_dtype,
            output_dtype=out_dtype,
            fixed_scale_divisor=divisor,
            epsilon=eps,
            std_ddof=int(std_ddof),
            percentile_low=p_low,
            percentile_high=p_high,
            quantile_interpolation=q_interp,
            constant_image_policy=c_policy,
            fit_cv_fold_states=bvals["fit_cv_fold_states"],
            train_partition_enabled=tr_acc,
            validation_partition_enabled=va_acc,
            test_partition_enabled=False,
            enforce_test_set_lock=bvals["enforce_test_set_lock"],
            generate_visualizations=bvals["generate_visualizations"],
            strict_integrity_verification=bvals["strict_integrity_verification"],
            allow_incompatible_overwrite=bvals["allow_incompatible_overwrite"],
            visualization_settings=viz_settings,
            config_fingerprint=cfg_fp,
        )
