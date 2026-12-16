"""Shared registry for approved Phase 5.1-5.4 operations and explicitly locked later stages."""

from pathlib import Path
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_operations import PIPELINES as RESOLUTION_PIPELINES
from typing import Dict, List, Type

from Contracts.feature_contracts import OperationMetadata, PipelineRegistryEntry
from DAL.Data_Preprocessing.Normalization.fixed_range_scaling import (
    FixedRangeScalingOperation,
)
from DAL.Data_Preprocessing.Normalization.global_percentile_normalization import (
    GlobalPercentileNormalizationOperation,
)
from DAL.Data_Preprocessing.Normalization.global_robust_scaling import (
    GlobalRobustScalingOperation,
)
from DAL.Data_Preprocessing.Normalization.global_zscore import GlobalZScoreOperation
from DAL.Data_Preprocessing.Normalization.per_image_minmax import (
    PerImageMinMaxOperation,
)
from DAL.Data_Preprocessing.Normalization.per_image_percentile_normalization import (
    PerImagePercentileNormalizationOperation,
)
from DAL.Data_Preprocessing.Normalization.per_image_zscore import (
    PerImageZScoreOperation,
)
from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)
from DAL.Data_Preprocessing.Raw_Baseline.dtype_conversion import Float32RepresentationOperation
from DAL.Data_Preprocessing.Raw_Baseline.raw_identity import RawPixelIdentityOperation
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import load_yaml_dict
from Utilities.phase_guard import assert_phase_approved
from DAL.Data_Preprocessing.Contrast_Enhancement.histogram_equalization import HistogramEqualizationOperation
from DAL.Data_Preprocessing.Contrast_Enhancement.clahe import CLAHEOperation
from DAL.Data_Preprocessing.Contrast_Enhancement.gamma_correction import GammaCorrectionOperation
from DAL.Data_Preprocessing.Contrast_Enhancement.local_contrast_normalization import LocalContrastNormalizationOperation
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_configuration import PIPELINE_OPERATIONS
from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_configuration import PIPELINE_OPERATIONS as NOISE_OPERATIONS
from DAL.Data_Preprocessing.Noise_Reduction.mean_filter import MeanFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.gaussian_filter import GaussianFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.median_filter import MedianFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.bilateral_filter import BilateralFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.wiener_filter import WienerFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.non_local_means import NonLocalMeansOperation
from DAL.Data_Preprocessing.Background_Correction.background_configuration import PIPELINE_OPERATIONS as BACKGROUND_OPERATIONS
from DAL.Data_Preprocessing.Background_Correction.gaussian_background import GaussianBackgroundOperation
from DAL.Data_Preprocessing.Background_Correction.median_background import MedianBackgroundOperation
from DAL.Data_Preprocessing.Background_Correction.morphological_tophat import WhiteTopHatOperation,BlackTopHatOperation
from DAL.Data_Preprocessing.Background_Correction.plane_background import PlaneBackgroundOperation
from DAL.Data_Preprocessing.Anomaly_Region_Extraction.candidate_operations import PIPELINES as CANDIDATE_PIPELINES


class OperationRegistry:
    """Catalogs approved native operations and preserves later operation locks."""

    def __init__(self) -> None:
        self._executable_ops: Dict[str, Type[BasePreprocessingOperation]] = {
            "raw_identity": RawPixelIdentityOperation,
            "raw_float": Float32RepresentationOperation,
            "fixed_range_scale": FixedRangeScalingOperation,
            "per_image_minmax": PerImageMinMaxOperation,
            "per_image_zscore": PerImageZScoreOperation,
            "global_zscore": GlobalZScoreOperation,
            "global_robust_scaling": GlobalRobustScalingOperation,
            "global_percentile_norm": GlobalPercentileNormalizationOperation,
            "per_image_percentile_norm": PerImagePercentileNormalizationOperation,
            "hist_eq": HistogramEqualizationOperation,
            "clahe": CLAHEOperation,
            "gamma": GammaCorrectionOperation,
            "local_contrast_norm": LocalContrastNormalizationOperation,
            "mean_filter": MeanFilterOperation,
            "gaussian_blur": GaussianFilterOperation,
            "median_filter": MedianFilterOperation,
            "bilateral": BilateralFilterOperation,
            "wiener_filter": WienerFilterOperation,
            "nlm_denoise": NonLocalMeansOperation,
            "gaussian_background_subtract": GaussianBackgroundOperation,
            "median_background_subtract": MedianBackgroundOperation,
            "square_white_tophat": WhiteTopHatOperation,
            "square_black_tophat": BlackTopHatOperation,
            "plane_background_subtract": PlaneBackgroundOperation,
        }
        self._locked_operations: Dict[str, str] = {
            "robust_iqr": "5.3",
            "percentile_clip": "5.3",
            "sobel_mag": "5.5",
            "unsharp_mask": "5.5",
            "tophat_bg_sub": "5.5",
            "white_tophat": "5.6",
            "resize_op": "5.7",
        }
        self._executable_ops.update({cls.operation_name:cls for cls in CANDIDATE_PIPELINES.values()})
        self._executable_ops.update({cls.operation_name:cls for cls in RESOLUTION_PIPELINES.values()})

    def instantiate(self, op_name: str, params: dict | None = None) -> BasePreprocessingOperation:
        if op_name in self._locked_operations:
            req_phase = self._locked_operations[op_name]
            assert_phase_approved(req_phase)
            raise RuntimeError(f"Operation '{op_name}' requires Phase {req_phase}.")
        if op_name not in self._executable_ops:
            raise KeyError(f"Unregistered preprocessing operation '{op_name}'.")
        op_cls = self._executable_ops[op_name]
        assert_phase_approved(op_cls.authorized_phase)
        return op_cls(params=params)

    def list_metadata(self) -> List[OperationMetadata]:
        meta: List[OperationMetadata] = []
        for _, cls in self._executable_ops.items():
            meta.append(cls().to_metadata(enabled=True))
        for op_name, phase in sorted(self._locked_operations.items()):
            fp = compute_canonical_json_sha256({"op": op_name, "phase": phase, "locked": True})
            meta.append(
                OperationMetadata(
                    operation_id="LOCKED",
                    operation_name=op_name,
                    operation_version="0.0.0",
                    input_representation={"shape": [40, 24], "channels": 1},
                    output_representation={"locked": True},
                    parameters={},
                    requires_fitting=False,
                    fit_scope="locked",
                    authorized_phase=phase,
                    enabled=False,
                    operation_fingerprint=fp,
                )
            )
        return meta


class PipelineRegistry:
    """Loads P0, independent N/C/D arms, and unchanged disabled research combinations."""

    def __init__(self, pipelines_yaml_path: Path, op_registry: OperationRegistry | None = None) -> None:
        self.pipelines_yaml_path = Path(pipelines_yaml_path).resolve()
        self.op_registry = op_registry or OperationRegistry()
        self._entries: Dict[str, PipelineRegistryEntry] = self._load_entries()

    def _load_entries(self) -> Dict[str, PipelineRegistryEntry]:
        raw = load_yaml_dict(self.pipelines_yaml_path)
        pipelines = raw.get("pipelines", {})
        if not isinstance(pipelines, dict) or not pipelines:
            raise ValueError(f"No pipelines mapping defined in '{self.pipelines_yaml_path}'.")

        entries: Dict[str, PipelineRegistryEntry] = {}
        for pid, spec in pipelines.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Pipeline '{pid}' specification must be a mapping.")
            auth_phase = str(spec.get("authorized_phase", "5.3"))
            enabled = bool(spec.get("enabled", False))
            steps = spec.get("steps", [])
            op_ids = [str(s.get("op_id", s.get("op", "UNKNOWN"))) for s in steps] if isinstance(steps, list) else []
            op_versions = {
                str(s.get("op_id", s.get("op", f"step_{i}"))): str(s.get("op_version", "0.0.0"))
                for i, s in enumerate(steps)
            } if isinstance(steps, list) else {}

            is_p0 = (pid == "P0" and auth_phase == "5.1")
            is_n_pipe = (pid.startswith("N") and auth_phase == "5.2")
            is_c_pipe = pid in PIPELINE_OPERATIONS and auth_phase == '5.3'
            is_d_pipe = pid in NOISE_OPERATIONS and auth_phase == '5.4'
            is_b_pipe = pid in BACKGROUND_OPERATIONS and auth_phase == '5.5'
            is_r_pipe = pid in CANDIDATE_PIPELINES and auth_phase == '5.6'
            is_s_pipe = pid in RESOLUTION_PIPELINES and auth_phase == '5.7'
            authorized = is_p0 or is_n_pipe or is_c_pipe or is_d_pipe or is_b_pipe or is_r_pipe or is_s_pipe

            if not authorized and enabled:
                raise PermissionError(
                    f"Pipeline '{pid}' is not explicitly authorized (authorized_phase='{auth_phase}')."
                )

            out_repr = {
                "shape": list(spec.get("target_size", [40, 24])),
                "channel_mode": str(spec.get("channel_mode", "gray_1ch")),
                "dtype": str(spec.get("output_dtype", "float32")),
                "intensity_scale": str(spec.get("intensity_scale", "locked")),
            }
            native_req = {"width": 24, "height": 40, "channels": 1, "dtype": "uint8"}
            fp = compute_canonical_json_sha256(
                {
                    "pipeline_id": pid,
                    "authorized_phase": auth_phase,
                    "enabled": enabled,
                    "steps": steps,
                    "native_req": native_req,
                    "output_representation": out_repr,
                }
            )
            entries[pid] = PipelineRegistryEntry(
                pipeline_id=pid,
                description=str(spec.get("description", "")),
                ordered_operation_ids=op_ids,
                operation_versions=op_versions,
                configuration=dict(spec),
                fit_scope=str(spec.get("fit_scope", "train_only" if spec.get("fit_on_train_only") else "stateless")),
                native_input_requirements=native_req,
                output_representation=out_repr,
                pipeline_fingerprint=fp,
                authorized_phase=auth_phase,
                authorized=authorized,
                enabled=enabled,
            )
        return entries

    def get(self, pipeline_id: str) -> PipelineRegistryEntry:
        if pipeline_id not in self._entries:
            raise KeyError(f"Unknown pipeline '{pipeline_id}'.")
        return self._entries[pipeline_id]

    def list_all(self) -> List[PipelineRegistryEntry]:
        return list(self._entries.values())
