"""Phase 5.8 Pipeline Integration package: composed train-fit / val-test-apply research pipelines."""

from DAL.Data_Preprocessing.Pipeline_Integration.composed_pipeline import (
    ComposedPreprocessingPipeline,
    build_integrated_pipeline,
    load_integrated_pipeline_registry,
    resolve_integrated_pipeline_id,
)
from DAL.Data_Preprocessing.Pipeline_Integration.integration_service import (
    PipelineIntegrationService,
    format_integration_summary_console,
)

__all__ = [
    "ComposedPreprocessingPipeline",
    "PipelineIntegrationService",
    "build_integrated_pipeline",
    "format_integration_summary_console",
    "load_integrated_pipeline_registry",
    "resolve_integrated_pipeline_id",
]
