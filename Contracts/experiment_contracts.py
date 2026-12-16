"""Experiment configuration, runtime profile, and pipeline status contracts (Contracts 19-21)."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    experiment_name: str
    task_types: List[str]
    dataset_version: str
    split_config: Dict[str, Any]
    preprocessing: Any
    features: Dict[str, Any]
    reduction: Dict[str, Any]
    models: List[Any]
    training: Any
    seeds: List[int] = field(default_factory=lambda: [42])
    output_dir: str = "Results"
    config_hash: str = ""


@dataclass(frozen=True)
class RuntimeProfile:
    feature_extract_ms_per_img: float = 0.0
    preprocess_ms_per_img: float = 0.0
    train_wall_time_sec: float = 0.0
    infer_b1_ms_per_img: float = 0.0
    infer_b64_ms_per_img: float = 0.0
    device_descriptor: str = ""
    peak_memory_mb: float = 0.0


@dataclass(frozen=True)
class PipelineStatus:
    phase_id: int
    phase_name: str
    approved: bool
    run_id: str
    stage: str
    status: Literal["locked", "planned", "running", "completed", "failed"]
    timestamp_utc: str = ""
    message: str = ""
