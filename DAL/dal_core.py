"""DALCore — Data Access Layer Core orchestrator.

Authorized Stages:
- Phase 4.1: Local dataset acquisition & SHA-256 integrity verification.
- Phase 4.2: Metadata ingestion, annotation mapping, native image inspection,
  and immutable original_20000 manifest construction.
- Phase 4.3: Dataset inspection, statistical quality assessment, validation,
  and EDA visualization reporting.
- Phase 4.4: Exact duplicate detection, verification, label-conflict audit,
  and non-executable policy preview.
- Phase 4.5: Deterministic exact duplicate resolution, representative selection,
  and conflicting-label quarantine manifest construction.
- Phase 4.6: Near-duplicate detection, multi-signal verification, and
  leakage-aware similarity group construction.
- Phase 4.7: Immutable dataset versioning (`clean_19972`) and lineage materialization.
- Phase 4.8: Leakage-aware outer 70/15/15 splitting, train-only 5-fold SGKF, and TestSetLock.
- Phase 4.9: End-to-end DAL foundation integration and verification.
- Phase 5.1: Modular preprocessing foundation, fit-scope safeguards, and P0 raw-pixel baseline.

All downstream execution stages (Phases 5.2-5.9, Feature Engineering, Models,
Training, Evaluation, UI) remain strictly locked.
"""

from pathlib import Path
from typing import Callable, List, Optional

from Configuration.schema_validator import ConfigurationValidator
from Contracts.dataset_contracts import (
    DatasetAcquisitionResult,
    DatasetInspectionResult,
    DatasetLoadingResult,
    DatasetSplittingResult,
    DatasetVersionResult,
    ExactDuplicateAuditResult,
    ExactDuplicateResolutionResult,
    FoundationVerificationResult,
    NearDuplicateAuditResult,
)
from Contracts.feature_contracts import NormalizationComparisonResult, PreprocessingResult
from DAL.Data_Acquisition.acquisition_status_reporter import AcquisitionOrchestrationService
from DAL.Data_Cleaning.Exact_Duplicate_Detection.exact_duplicate_service import (
    ExactDuplicateAuditService,
)
from DAL.Data_Cleaning.Label_Conflict_Handling.resolution_service import (
    ExactDuplicateResolutionService,
)
from DAL.Data_Cleaning.Near_Duplicate_Detection.near_duplicate_service import (
    NearDuplicateAuditService,
)
from DAL.Data_Preprocessing.preprocessing_core import PreprocessingCore
from DAL.Data_Splitting.splitting_service import DatasetSplittingService
from DAL.Dataset_Inspection_and_Validation.inspection_service import (
    DatasetInspectionOrchestrationService,
)
from DAL.Dataset_Loading.loading_status_reporter import DatasetLoadingOrchestrationService
from DAL.Dataset_Versioning.versioning_service import DatasetVersioningService
from DAL.Foundation_Verification.foundation_audit_service import FoundationAuditService
from Utilities.logging_utils import get_logger, log_warnings_and_errors
from Utilities.phase_guard import assert_phase_approved


class DALCore:
    """Core orchestrator for the Data Access Layer."""

    PHASE_ACQUISITION = "4.1"
    PHASE_DATASET_LOADING = "4.2"
    PHASE_DATASET_INSPECTION = "4.3"
    PHASE_EXACT_DUPLICATES = "4.4"
    PHASE_EXACT_RESOLUTION = "4.5"
    PHASE_NEAR_DUPLICATES = "4.6"
    PHASE_VERSIONING = "4.7"
    PHASE_SPLITTING = "4.8"
    PHASE_FOUNDATION = "4.9"
    PHASE_PREPROCESSING_BASELINE = "5.1"
    PHASE_NORMALIZATION = "5.2"
    PHASE_FULL_DAL = 4

    def __init__(self, project_root: Optional[Path] = None) -> None:
        self._validator = ConfigurationValidator(project_root=project_root)
        self.project_root = self._validator.project_root
        self._logger = get_logger("DALCore")

    def run_acquisition(
        self, config_path: Optional[Path] = None
    ) -> DatasetAcquisitionResult:
        """Execute strictly Phase 4.1 dataset discovery and integrity verification."""
        assert_phase_approved(self.PHASE_ACQUISITION)
        config = self._validator.load_acquisition_config(config_path=config_path)
        service = AcquisitionOrchestrationService()
        result = service.execute(config)
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_dataset_loading(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> DatasetLoadingResult:
        """Execute Phase 4.2 dataset loading and immutable original_20000 manifest persistence."""
        assert_phase_approved(self.PHASE_DATASET_LOADING)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        load_config = self._validator.load_loading_config(config_path=config_path)
        acq_result = AcquisitionOrchestrationService().execute(acq_config)
        service = DatasetLoadingOrchestrationService()
        result = service.execute(
            acq_config=acq_config,
            load_config=load_config,
            acq_result=acq_result,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_dataset_inspection(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> DatasetInspectionResult:
        """Execute Phase 4.3 inspection, quality assessment, validation & EDA reporting."""
        assert_phase_approved(self.PHASE_DATASET_INSPECTION)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        load_config = self._validator.load_loading_config(config_path=config_path)
        insp_config = self._validator.load_inspection_config(config_path=config_path)
        acq_result = AcquisitionOrchestrationService().execute(acq_config)
        service = DatasetInspectionOrchestrationService()
        result = service.execute(
            acq_config=acq_config,
            insp_config=insp_config,
            acq_result=acq_result,
            expected_class_counts=load_config.expected_class_counts,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_exact_duplicate_detection(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> ExactDuplicateAuditResult:
        """Execute strictly Phase 4.4 non-destructive exact duplicate & label conflict audit."""
        assert_phase_approved(self.PHASE_EXACT_DUPLICATES)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        insp_config = self._validator.load_inspection_config(config_path=config_path)
        dup_config = self._validator.load_exact_duplicate_config(config_path=config_path)
        acq_result = AcquisitionOrchestrationService().execute(acq_config)
        service = ExactDuplicateAuditService()
        result = service.execute(
            acq_config=acq_config,
            insp_config=insp_config,
            dup_config=dup_config,
            acq_result=acq_result,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_exact_duplicate_resolution(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> ExactDuplicateResolutionResult:
        """Execute strictly Phase 4.5 deterministic exact duplicate resolution and conflict quarantine."""
        assert_phase_approved(self.PHASE_EXACT_RESOLUTION)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        insp_config = self._validator.load_inspection_config(config_path=config_path)
        res_config = self._validator.load_exact_resolution_config(config_path=config_path)
        acq_result = AcquisitionOrchestrationService().execute(acq_config)
        service = ExactDuplicateResolutionService()
        result = service.execute(
            acq_config=acq_config,
            insp_config=insp_config,
            res_config=res_config,
            acq_result=acq_result,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_near_duplicate_detection(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> NearDuplicateAuditResult:
        """Execute strictly Phase 4.6 near-duplicate detection & leakage-aware group audit."""
        assert_phase_approved(self.PHASE_NEAR_DUPLICATES)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        insp_config = self._validator.load_inspection_config(config_path=config_path)
        near_config = self._validator.load_near_duplicate_config(config_path=config_path)
        acq_result = AcquisitionOrchestrationService().execute(acq_config)
        service = NearDuplicateAuditService()
        result = service.execute(
            acq_config=acq_config,
            insp_config=insp_config,
            near_config=near_config,
            acq_result=acq_result,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_dataset_versioning(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> DatasetVersionResult:
        """Execute Phase 4.7 immutable logical dataset versioning (clean_19972)."""
        assert_phase_approved(self.PHASE_VERSIONING)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        insp_config = self._validator.load_inspection_config(config_path=config_path)
        ver_config = self._validator.load_dataset_versioning_config(config_path=config_path)
        acq_result = AcquisitionOrchestrationService().execute(acq_config)
        service = DatasetVersioningService()
        result = service.execute(
            acq_config=acq_config,
            insp_config=insp_config,
            ver_config=ver_config,
            acq_result=acq_result,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_dataset_splitting(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> DatasetSplittingResult:
        """Execute Phase 4.8 leakage-aware 70/15/15 split and train-only 5-fold SGKF."""
        assert_phase_approved(self.PHASE_SPLITTING)
        split_config = self._validator.load_dataset_splitting_config(config_path=config_path)
        service = DatasetSplittingService()
        result = service.execute(
            split_config=split_config,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_foundation_verification(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        version_result: Optional[DatasetVersionResult] = None,
        split_result: Optional[DatasetSplittingResult] = None,
    ) -> FoundationVerificationResult:
        """Execute Phase 4.9 complete DAL foundation verification audit (Phases 4.1-4.8)."""
        assert_phase_approved(self.PHASE_FOUNDATION)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        ver_config = self._validator.load_dataset_versioning_config(config_path=config_path)
        split_config = self._validator.load_dataset_splitting_config(config_path=config_path)
        foundation_config = self._validator.load_dal_foundation_config(config_path=config_path)
        acq_result = AcquisitionOrchestrationService().execute(acq_config)
        service = FoundationAuditService()
        result = service.execute(
            acq_config=acq_config,
            ver_config=ver_config,
            split_config=split_config,
            foundation_config=foundation_config,
            acq_result=acq_result,
            version_result=version_result,
            split_result=split_result,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_data_foundation(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> FoundationVerificationResult:
        """Orchestrate complete DAL foundation (Phases 4.1 -> 4.9), reusing verified upstream artifacts safely."""
        assert_phase_approved(self.PHASE_FOUNDATION)
        cb = progress_callback or (lambda _msg: None)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        ver_config = self._validator.load_dataset_versioning_config(config_path=config_path)
        split_config = self._validator.load_dataset_splitting_config(config_path=config_path)
        foundation_config = self._validator.load_dal_foundation_config(config_path=config_path)

        cb("[4.1] Running acquisition & raw checksum verification...")
        self.run_acquisition(config_path=config_path)

        reuse = foundation_config.reuse_verified_artifacts
        orig_fp_file = Path(ver_config.source_manifest_dir) / "manifest_fingerprint.sha256"
        exact_fp_file = Path(ver_config.source_exact_audit_dir) / "audit_fingerprint.sha256"
        policy_fp_file = Path(ver_config.source_cleaning_decision_dir) / "policy_fingerprint.sha256"
        near_fp_file = Path(ver_config.source_near_audit_dir) / "near_duplicate_audit_fingerprint.sha256"

        if not reuse or not orig_fp_file.is_file():
            cb("[4.2] Building original dataset manifest...")
            self.run_dataset_loading(config_path=config_path)

        insp_config = self._validator.load_inspection_config(config_path=config_path)
        insp_fp_file = Path(insp_config.inspection_output_dir) / "inspection_fingerprint.sha256"
        if not reuse or not insp_fp_file.is_file():
            cb("[4.3] Running dataset inspection & EDA...")
            self.run_dataset_inspection(config_path=config_path)

        if not reuse or not exact_fp_file.is_file():
            cb("[4.4] Running exact duplicate detection...")
            self.run_exact_duplicate_detection(config_path=config_path, progress_callback=cb)

        if not reuse or not policy_fp_file.is_file():
            cb("[4.5] Running exact duplicate resolution & conflict quarantine...")
            self.run_exact_duplicate_resolution(config_path=config_path, progress_callback=cb)

        clean_dir = Path(ver_config.output_version_dir)
        split_dir = Path(split_config.output_split_dir)
        if not near_fp_file.is_file() or (not reuse and not clean_dir.exists() and not split_dir.exists()):
            cb("[4.6] Running near-duplicate detection & grouping...")
            self.run_near_duplicate_detection(config_path=config_path, progress_callback=cb)

        cb("[4.7] Materializing immutable clean dataset version...")
        ver_res = self.run_dataset_versioning(config_path=config_path, progress_callback=cb)

        cb("[4.8] Executing leakage-aware outer split & 5-fold Train SGKF...")
        split_res = self.run_dataset_splitting(config_path=config_path, progress_callback=cb)

        cb("[4.9] Verifying complete DAL foundation...")
        return self.run_foundation_verification(
            config_path=config_path,
            progress_callback=cb,
            version_result=ver_res,
            split_result=split_res,
        )

    def run_preprocessing_baseline(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> PreprocessingResult:
        """Execute strictly Phase 5.1 P0 native raw-pixel baseline on train & validation splits."""
        assert_phase_approved(self.PHASE_PREPROCESSING_BASELINE)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        pre_config = self._validator.load_preprocessing_config(config_path=config_path)
        core = PreprocessingCore()
        result = core.execute_baseline(
            acq_config=acq_config,
            pre_config=pre_config,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_normalization(
        self,
        config_path: Optional[Path] = None,
        target_pipelines: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> NormalizationComparisonResult:
        """Execute Phase 5.2 independent N1-N7 normalization pipelines on authorized splits."""
        assert_phase_approved(self.PHASE_NORMALIZATION)
        acq_config = self._validator.load_acquisition_config(config_path=config_path)
        nrm_config = self._validator.load_normalization_config(config_path=config_path)
        core = PreprocessingCore()
        result = core.execute_normalization(
            acq_config=acq_config,
            nrm_config=nrm_config,
            target_pipelines=target_pipelines,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_background(self,config_path=None,target_pipelines=None,progress_callback=None):
        """Execute Phase 5.5 through the authoritative preprocessing core."""
        assert_phase_approved('5.5')
        acquisition=self._validator.load_acquisition_config(config_path)
        config=self._validator.load_background_config(config_path)
        result=PreprocessingCore().execute_background(acquisition,config,target_pipelines,progress_callback)
        log_warnings_and_errors(self._logger,result.warnings,result.errors)
        return result

    def run_resolution(self,config_path=None,target_pipelines=None,progress_callback=None):
        """Run independent grayscale resolution alternatives through the existing Core."""
        assert_phase_approved('5.7')
        acquisition=self._validator.load_acquisition_config(config_path)
        config=self._validator.load_resolution_config(config_path)
        return PreprocessingCore().execute_resolution(acquisition,config,target_pipelines,progress_callback)

    def run_pipeline_integration(
        self,
        config_path: Optional[Path] = None,
        target_pipelines: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ):
        """Execute Phase 5.8 composed research preprocessing pipeline integration."""
        assert_phase_approved("5.8")
        acquisition = self._validator.load_acquisition_config(config_path)
        res_config = self._validator.load_resolution_config(config_path)
        integration_section = self._validator.load_pipeline_integration_config(config_path)
        result = PreprocessingCore().execute_pipeline_integration(
            acq_config=acquisition,
            res_config=res_config,
            integration_section=integration_section,
            target_pipelines=target_pipelines,
            progress_callback=progress_callback,
        )
        log_warnings_and_errors(self._logger, result.warnings, result.errors)
        return result

    def run_final_preprocessing_verification(
        self,
        config_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> dict:
        """Execute Phase 5.9 comprehensive verification across all 49 preprocessing pipelines."""
        assert_phase_approved("5.9")
        acquisition = self._validator.load_acquisition_config(config_path)
        res_config = self._validator.load_resolution_config(config_path)
        integration_section = self._validator.load_pipeline_integration_config(config_path)
        verification_section = self._validator.load_final_verification_config(config_path)
        return PreprocessingCore().execute_final_verification(
            acq_config=acquisition,
            res_config=res_config,
            integration_section=integration_section,
            verification_section=verification_section,
            progress_callback=progress_callback,
        )

    def run_anomaly_regions(self,config_path=None,target_pipelines=None,progress_callback=None):
        """Extract relative-intensity candidate masks, never new dataset labels."""
        assert_phase_approved('5.6')
        acquisition=self._validator.load_acquisition_config(config_path)
        config=self._validator.load_candidate_config(config_path)
        return PreprocessingCore().execute_candidates(acquisition,config,target_pipelines,progress_callback)

    def run_noise_reduction(self,config_path=None,target_pipelines=None,progress_callback=None):
        """Execute independent native denoising through the existing cores."""
        assert_phase_approved('5.4')
        acquisition=self._validator.load_acquisition_config(config_path)
        config=self._validator.load_noise_reduction_config(config_path)
        result=PreprocessingCore().execute_noise_reduction(acquisition,config,target_pipelines,progress_callback)
        log_warnings_and_errors(self._logger,result.warnings,result.errors)
        return result

    def run_contrast(self,config_path=None,target_pipelines=None,progress_callback=None):
        """Execute Phase 5.3 through the existing DAL and preprocessing orchestration."""
        assert_phase_approved('5.3')
        acquisition=self._validator.load_acquisition_config(config_path)
        contrast=self._validator.load_contrast_config(config_path)
        result=PreprocessingCore().execute_contrast(acquisition,contrast,target_pipelines,progress_callback)
        log_warnings_and_errors(self._logger,result.warnings,result.errors)
        return result

    def execute_placeholder(self) -> None:
        """Guard downstream Phase 4+ DAL operations until explicitly authorized."""
        assert_phase_approved(self.PHASE_FULL_DAL)
        raise NotImplementedError("Downstream DAL stages (5+) are not yet authorized.")
