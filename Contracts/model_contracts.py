"""Model, training config, checkpoint, and complexity contracts (Contracts 11-14)."""

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional, Tuple


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    paradigm: Literal["classical", "deep_native", "deep_transfer", "literature_approx"]
    architecture_name: str
    num_classes: int
    input_shape: Tuple[int, ...]
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    pretrained: bool = False
    is_approximate_lit_ref: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    task_type: Literal["binary", "multiclass_12"]
    seed: int = 42
    imbalance_strategy: Literal["none", "class_weight", "sqrt_weight", "focal", "train_fold_smote"] = "class_weight"
    augmentation_policy: str = "none"
    cv_folds: int = 5
    max_epochs: int = 60
    batch_size: int = 64
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_metric: str = "val_macro_f1"
    patience: int = 12


@dataclass(frozen=True)
class CheckpointMetadata:
    run_id: str
    model_id: str
    artifact_path: str
    best_epoch: Optional[int] = None
    best_val_score: float = 0.0
    trainable_params: Optional[int] = None
    total_params: Optional[int] = None
    disk_size_mb: float = 0.0


@dataclass(frozen=True)
class ModelComplexitySummary:
    model_id: str
    total_params: int
    trainable_params: int
    macs: Optional[int] = None
    flops: Optional[int] = None
    input_shape: Tuple[int, ...] = ()
