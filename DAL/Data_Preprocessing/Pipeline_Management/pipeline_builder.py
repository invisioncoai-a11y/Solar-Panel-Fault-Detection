"""Builder resolving approved Phase 5.1 pipeline executables from config and registry."""

from pathlib import Path

from Contracts.feature_contracts import PipelineRegistryEntry, PreprocessingConfig
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import (
    OperationRegistry,
    PipelineRegistry,
)
from DAL.Data_Preprocessing.Raw_Baseline.raw_baseline_pipeline import RawBaselinePipeline
from Utilities.phase_guard import assert_phase_approved


def build_authorized_pipeline(
    pre_config: PreprocessingConfig,
) -> tuple[RawBaselinePipeline, PipelineRegistryEntry, PipelineRegistry]:
    """Build only authorized Phase 5.1 pipeline (`P0`), enforcing locks on `P1..P5`."""
    assert_phase_approved("5.1")
    op_reg = OperationRegistry()
    pipe_reg = PipelineRegistry(Path(pre_config.pipelines_config_path), op_registry=op_reg)
    entry = pipe_reg.get(pre_config.active_pipeline)

    assert_phase_approved(entry.authorized_phase)
    if not entry.authorized or not entry.enabled or entry.pipeline_id != "P0":
        raise PermissionError(
            f"Pipeline '{entry.pipeline_id}' is not authorized/enabled in Phase 5.1."
        )

    # Validate individual step operations through OperationRegistry before building P0
    for step in entry.configuration.get("steps", []):
        op_name = str(step.get("op", ""))
        params = {k: v for k, v in step.items() if k not in ("op_id", "op", "op_version")}
        op_reg.instantiate(op_name, params=params)

    pipeline = RawBaselinePipeline.from_config(pre_config)
    return pipeline, entry, pipe_reg


def build_contrast_pipeline(config, pipeline_id, registry=None):
    """Build exactly one stateless native contrast operation through the shared registry."""
    from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_configuration import PIPELINE_OPERATIONS
    assert_phase_approved('5.3')
    if pipeline_id not in config.active_pipelines:
        raise PermissionError('Inactive or unauthorized contrast pipeline.')
    registry = registry or PipelineRegistry(Path(config.source.pipelines_config_path))
    entry = registry.get(pipeline_id)
    steps = entry.configuration.get('steps', [])
    name, oid = PIPELINE_OPERATIONS[pipeline_id]
    if not entry.authorized or not entry.enabled or entry.authorized_phase != '5.3':
        raise PermissionError('Contrast pipeline is not authorized/enabled.')
    if len(steps)!=1 or steps[0].get('op')!=name or steps[0].get('op_id')!=oid or steps[0].get('op_version')!='1.0.0':
        raise ValueError('Contrast requires exactly its registered independent operation and version.')
    if entry.fit_scope!='stateless' or entry.configuration.get('fit_on_train_only') is not False:
        raise ValueError('Contrast operations must not fit dataset-level parameters.')
    representation=entry.output_representation
    if representation['shape']!=[40,24] or representation['channel_mode']!='gray_1ch' or representation['dtype']!='float32':
        raise ValueError('Contrast must preserve native shape and grayscale channels.')
    op=registry.op_registry.instantiate(name,{k:v for k,v in steps[0].items() if k not in ('op','op_id','op_version')})
    if representation['intensity_scale']!=op.output_representation['intensity_scale']:
        raise ValueError('Contrast output scale disagrees with its operation.')
    return op,entry
