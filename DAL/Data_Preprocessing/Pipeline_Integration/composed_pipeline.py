"""Composable leakage-safe preprocessing pipeline engine supporting stateless, stateful, and dual-channel specs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Background_Correction.gaussian_background import (
    GaussianBackgroundOperation,
)
from DAL.Data_Preprocessing.Contrast_Enhancement.clahe import CLAHEOperation
from DAL.Data_Preprocessing.Noise_Reduction.bilateral_filter import BilateralFilterOperation
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_operations import resize_float
from Utilities.hashing import compute_canonical_json_sha256
from Utilities.io_utils import atomic_write_json, load_yaml_dict
from Utilities.phase_guard import assert_phase_approved


@dataclass
class _SequentialBranch:
    """Ordered step chain producing a single 2D float32 plane from uint8 (40, 24) input."""

    steps: List[Dict[str, Any]]
    fitted_params: Dict[int, Dict[str, float]] = field(default_factory=dict)
    _op_cache: Dict[int, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def requires_fitting(self) -> bool:
        return any(s["op"] == "global_zscore" for s in self.steps)

    @property
    def is_fitted(self) -> bool:
        for idx, step in enumerate(self.steps):
            if step["op"] == "global_zscore" and idx not in self.fitted_params:
                return False
        return True

    def _get_cached_op(self, idx: int, step: Dict[str, Any]) -> Any:
        if idx in self._op_cache:
            return self._op_cache[idx]
        op = step["op"]
        if op == "clahe":
            inst = CLAHEOperation(
                params={
                    "clip_limit": float(step.get("clip_limit", 2.0)),
                    "tile_grid": list(step.get("tile_grid", [2, 2])),
                }
            )
        elif op == "bilateral":
            inst = BilateralFilterOperation(
                params={
                    "diameter": int(step.get("diameter", 3)),
                    "sigma_color": float(step.get("sigma_color", 15.0)),
                    "sigma_space": float(step.get("sigma_space", 1.5)),
                }
            )
        elif op == "gaussian_background_subtract":
            inst = GaussianBackgroundOperation(
                params={
                    "kernel_size": int(step.get("kernel_size", 9)),
                    "sigma": float(step.get("sigma", 2.0)),
                }
            )
        else:
            inst = None
        self._op_cache[idx] = inst
        return inst

    def _run_stateless_step(self, idx: int, step: Dict[str, Any], arr: np.ndarray) -> np.ndarray:
        op = step["op"]
        if op == "raw_float":
            scale = float(step.get("scale", 1.0))
            out = arr.astype(np.float32) / np.float32(scale if scale != 0.0 else 1.0)
            return out.astype(np.float32, copy=False)
        if op == "fixed_range_scale":
            divisor = float(step.get("divisor", 255.0))
            return (arr.astype(np.float32) / np.float32(divisor)).astype(np.float32, copy=False)
        if op == "per_image_zscore":
            f64 = arr.astype(np.float64, copy=False)
            eps = float(step.get("eps", 1.0e-8))
            ddof = int(step.get("ddof", 0))
            mean = float(np.mean(f64))
            std = float(np.std(f64, ddof=ddof))
            if std <= eps:
                return np.zeros(f64.shape, dtype=np.float32)
            return ((f64 - mean) / std).astype(np.float32)
        if op in ("clahe", "bilateral", "gaussian_background_subtract"):
            return self._get_cached_op(idx, step).transform(arr.astype(np.uint8, copy=False))
        if op == "resize_bilinear_square224":
            return resize_float(arr.astype(np.float32, copy=False), (224, 224), "bilinear", padded=False)
        if op == "resize_bilinear_aspectpad224":
            return resize_float(arr.astype(np.float32, copy=False), (224, 224), "bilinear", padded=True)
        raise ValueError(f"Unsupported step operation '{op}' in ComposedPreprocessingPipeline.")

    def fit(self, train_arrays: Sequence[np.ndarray]) -> Dict[int, Dict[str, float]]:
        self.fitted_params.clear()
        current = list(train_arrays)
        for idx, step in enumerate(self.steps):
            if step["op"] == "global_zscore":
                eps = float(step.get("eps", 1.0e-8))
                ddof = int(step.get("ddof", 0))
                total_sum = 0.0
                total_sq = 0.0
                total_n = 0
                for a in current:
                    f64 = a.astype(np.float64, copy=False)
                    total_sum += float(np.sum(f64))
                    total_sq += float(np.sum(f64 * f64))
                    total_n += int(f64.size)
                if total_n == 0:
                    raise ValueError("Cannot fit global_zscore on empty sample population.")
                mean = total_sum / float(total_n)
                var = max(0.0, (total_sq / float(total_n)) - (mean * mean))
                if ddof == 1 and total_n > 1:
                    var = var * (float(total_n) / float(total_n - 1))
                std = float(np.sqrt(var))
                fallback = std <= eps
                params = {
                    "mean": float(mean),
                    "std": float(std),
                    "eps": eps,
                    "ddof": ddof,
                    "fallback_zero": bool(fallback),
                    "pixel_count": int(total_n),
                    "image_count": int(len(current)),
                }
                self.fitted_params[idx] = params
                if idx < len(self.steps) - 1:
                    current = [
                        self._apply_fitted_step(idx, a) for a in current
                    ]
            else:
                if idx < len(self.steps) - 1:
                    current = [self._run_stateless_step(idx, step, a) for a in current]
        return dict(self.fitted_params)

    def _apply_fitted_step(self, idx: int, arr: np.ndarray) -> np.ndarray:
        if idx not in self.fitted_params:
            raise PermissionError("Stateful preprocessing step must be fitted strictly on training data before transform().")
        p = self.fitted_params[idx]
        f64 = arr.astype(np.float64, copy=False)
        if p.get("fallback_zero", False) or p["std"] <= p["eps"]:
            return np.zeros(f64.shape, dtype=np.float32)
        return ((f64 - p["mean"]) / p["std"]).astype(np.float32)

    def transform(self, array: np.ndarray) -> np.ndarray:
        cur: np.ndarray = array
        for idx, step in enumerate(self.steps):
            if step["op"] == "global_zscore":
                cur = self._apply_fitted_step(idx, cur)
            else:
                cur = self._run_stateless_step(idx, step, cur)
        return cur.astype(np.float32, copy=False)


class ComposedPreprocessingPipeline:
    """Unified Phase 5.8 composable pipeline enforcing FitScopeToken on all stateful fits."""

    def __init__(self, pipeline_id: str, spec: Dict[str, Any]) -> None:
        self.pipeline_id = str(pipeline_id)
        self.spec = dict(spec)
        self.channel_mode = str(spec.get("channel_mode", "gray_1ch"))
        self.output_shape = tuple(int(v) for v in spec.get("output_shape", [40, 24]))
        self.output_channels = int(spec.get("output_channels", 1))
        self.fit_scope = str(spec.get("fit_scope", "stateless"))
        self.research_alias = str(spec.get("research_alias", pipeline_id))
        self.fit_scope_token: Optional[FitScopeToken] = None

        if "branches" in spec:
            self.branches: List[Tuple[str, _SequentialBranch]] = [
                (str(b["branch_name"]), _SequentialBranch(steps=list(b["steps"])))
                for b in spec["branches"]
            ]
        else:
            self.branches = [
                ("main", _SequentialBranch(steps=list(spec.get("steps", []))))
            ]

    @property
    def requires_fitting(self) -> bool:
        return any(branch.requires_fitting for _, branch in self.branches)

    @property
    def is_fitted(self) -> bool:
        if not self.requires_fitting:
            return True
        return self.fit_scope_token is not None and all(b.is_fitted for _, b in self.branches)

    @staticmethod
    def validate_native_uint8(array: np.ndarray) -> None:
        if not isinstance(array, np.ndarray):
            raise ValueError("Input image must be a numpy.ndarray.")
        if array.dtype != np.uint8:
            raise ValueError(f"Expected uint8 native image, got {array.dtype}.")
        if array.shape != (40, 24):
            raise ValueError(f"Expected native grayscale shape (40, 24), got {array.shape}.")

    def fit(
        self,
        train_arrays: Sequence[np.ndarray],
        fit_scope_token: Optional[FitScopeToken],
    ) -> "ComposedPreprocessingPipeline":
        """Fit any stateful steps strictly on an authorized training population."""
        if self.requires_fitting:
            if not isinstance(fit_scope_token, FitScopeToken):
                raise PermissionError(
                    f"Pipeline '{self.pipeline_id}' requires a verified FitScopeToken from FitScopeGuard."
                )
            if not fit_scope_token.outer_test_excluded or not fit_scope_token.outer_validation_excluded:
                raise PermissionError(
                    f"FitScopeToken rejected for '{self.pipeline_id}': validation and test samples must be excluded."
                )
            if fit_scope_token.sample_count != len(train_arrays):
                raise ValueError(
                    f"Train array count ({len(train_arrays)}) != FitScopeToken sample_count ({fit_scope_token.sample_count})."
                )
        for arr in train_arrays:
            self.validate_native_uint8(arr)
        for _, branch in self.branches:
            if branch.requires_fitting:
                branch.fit(train_arrays)
        self.fit_scope_token = fit_scope_token
        return self

    def transform(self, array: np.ndarray) -> np.ndarray:
        """Transform a single native (40, 24) uint8 image deterministically to float32."""
        self.validate_native_uint8(array)
        if not self.is_fitted:
            raise PermissionError(f"Pipeline '{self.pipeline_id}' has not been fitted on training data.")
        planes = [branch.transform(array) for _, branch in self.branches]
        if len(planes) == 1:
            out = planes[0]
        else:
            out = np.stack(planes, axis=0).astype(np.float32)
        if out.shape != self.output_shape or out.dtype != np.float32:
            raise ValueError(
                f"Output mismatch in '{self.pipeline_id}': got {out.shape}/{out.dtype}, expected {self.output_shape}/float32."
            )
        if not np.all(np.isfinite(out)):
            raise ValueError(f"Non-finite values detected in output of '{self.pipeline_id}'.")
        return out

    def transform_batch(self, arrays: Iterable[np.ndarray]) -> np.ndarray:
        """Transform a batch/sequence of native uint8 images into a contiguous float32 array."""
        outputs = [self.transform(a) for a in arrays]
        if not outputs:
            return np.empty((0, *self.output_shape), dtype=np.float32)
        return np.stack(outputs, axis=0).astype(np.float32)

    def get_state_dict(self) -> Dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id,
            "research_alias": self.research_alias,
            "requires_fitting": self.requires_fitting,
            "fit_scope": self.fit_scope,
            "output_shape": list(self.output_shape),
            "output_channels": self.output_channels,
            "channel_mode": self.channel_mode,
            "fit_scope_token": (
                {
                    "fit_scope": self.fit_scope_token.fit_scope,
                    "population_fingerprint": self.fit_scope_token.population_fingerprint,
                    "sample_count": self.fit_scope_token.sample_count,
                    "cv_fold_id": self.fit_scope_token.cv_fold_id,
                }
                if self.fit_scope_token is not None
                else None
            ),
            "branches": [
                {
                    "branch_name": bname,
                    "fitted_params": {str(k): v for k, v in branch.fitted_params.items()},
                }
                for bname, branch in self.branches
            ],
        }

    def get_fingerprint(self) -> str:
        return compute_canonical_json_sha256({"spec": self.spec, "state": self.get_state_dict()})

    def save_state(self, path: Path) -> str:
        state = self.get_state_dict()
        state["state_fingerprint"] = self.get_fingerprint()
        atomic_write_json(Path(path), state)
        return str(state["state_fingerprint"])

    @classmethod
    def from_state_dict(cls, spec: Dict[str, Any], state: Dict[str, Any]) -> "ComposedPreprocessingPipeline":
        pipe = cls(pipeline_id=state["pipeline_id"], spec=spec)
        tok = state.get("fit_scope_token")
        if tok is not None:
            pipe.fit_scope_token = FitScopeToken(
                fit_scope=str(tok["fit_scope"]),
                population_fingerprint=str(tok["population_fingerprint"]),
                sample_count=int(tok["sample_count"]),
                cv_fold_id=tok.get("cv_fold_id"),
                outer_validation_excluded=True,
                outer_test_excluded=True,
                fold_validation_excluded=tok.get("cv_fold_id") is not None,
            )
        state_branches = {b["branch_name"]: b["fitted_params"] for b in state.get("branches", [])}
        for bname, branch in pipe.branches:
            if bname in state_branches:
                branch.fitted_params = {int(k): v for k, v in state_branches[bname].items()}
        return pipe


def load_integrated_pipeline_registry(
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load Configuration/integrated_pipelines.yaml."""
    assert_phase_approved("5.8")
    root = Path(__file__).resolve().parents[3]
    path = Path(config_path) if config_path is not None else (root / "Configuration" / "integrated_pipelines.yaml")
    return load_yaml_dict(path.resolve())


def resolve_integrated_pipeline_id(
    alias_or_id: str, config_path: Optional[Path] = None
) -> str:
    """Resolve either an alias (e.g. 'P1', 'P2', 'P5_warp') or explicit ID ('INT_P1_global_zscore_v1')."""
    reg = load_integrated_pipeline_registry(config_path)
    aliases = reg.get("research_aliases", {})
    pipes = reg.get("integrated_pipelines", {})
    key = str(alias_or_id).strip()
    if key in pipes:
        return key
    if key in aliases and aliases[key] in pipes:
        return str(aliases[key])
    raise KeyError(f"Unknown integrated preprocessing pipeline or alias: '{alias_or_id}'.")


def build_integrated_pipeline(
    alias_or_id: str, config_path: Optional[Path] = None
) -> ComposedPreprocessingPipeline:
    """Construct a ComposedPreprocessingPipeline from Configuration/integrated_pipelines.yaml."""
    reg = load_integrated_pipeline_registry(config_path)
    pid = resolve_integrated_pipeline_id(alias_or_id, config_path)
    spec = reg["integrated_pipelines"][pid]
    return ComposedPreprocessingPipeline(pipeline_id=pid, spec=spec)
