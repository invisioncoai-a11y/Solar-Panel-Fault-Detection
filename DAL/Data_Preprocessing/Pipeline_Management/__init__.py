"""Phase 5.1 Pipeline Management Subpackage."""

from DAL.Data_Preprocessing.Pipeline_Management.base_preprocessing_operation import (
    BasePreprocessingOperation,
)
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import (
    LoadedPartitionBundle,
    PartitionAwareLoader,
)

def __getattr__(name):
    """Resolve orchestration exports lazily so operators can import their base class."""
    from importlib import import_module

    modules = {
        "OperationRegistry": "operation_registry",
        "PipelineRegistry": "operation_registry",
        "build_authorized_pipeline": "pipeline_builder",
        "PipelineExecutionStats": "pipeline_executor",
        "execute_baseline_pipeline": "pipeline_executor",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{modules[name]}"), name)

__all__ = [
    "BasePreprocessingOperation",
    "FitScopeGuard",
    "LoadedPartitionBundle",
    "OperationRegistry",
    "PartitionAwareLoader",
    "PipelineExecutionStats",
    "PipelineRegistry",
    "build_authorized_pipeline",
    "execute_baseline_pipeline",
]
