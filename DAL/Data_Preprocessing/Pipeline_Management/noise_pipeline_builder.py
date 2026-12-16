"""Denoising builder extension; shared Phase 5.3 hash-bound builder stays immutable."""
from pathlib import Path
from Utilities.phase_guard import assert_phase_approved
from .operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_configuration import PIPELINE_OPERATIONS

def build_noise_pipeline(config,pipeline_id,registry=None):
    assert_phase_approved('5.4')
    if pipeline_id not in config.active_pipelines:raise PermissionError('Inactive or unauthorized denoising pipeline.')
    registry=registry or PipelineRegistry(Path(config.source.pipelines_config_path));entry=registry.get(pipeline_id)
    name,oid=PIPELINE_OPERATIONS[pipeline_id];steps=entry.configuration.get('steps',[])
    if not entry.authorized or not entry.enabled or entry.authorized_phase!='5.4':raise PermissionError('Denoising pipeline is not approved.')
    if len(steps)!=1 or steps[0].get('op')!=name or steps[0].get('op_id')!=oid or steps[0].get('op_version')!='1.0.0':
        raise ValueError('Exactly one independent registered denoising operation is required.')
    if entry.fit_scope!='stateless' or entry.configuration.get('fit_on_train_only') is not False:raise ValueError('Denoising must remain stateless.')
    if entry.output_representation!={'shape':[40,24],'channel_mode':'gray_1ch','dtype':'float32','intensity_scale':'0_to_255'}:
        raise ValueError('Denoising must preserve native geometry and DN intensity scale.')
    op=registry.op_registry.instantiate(name,{k:v for k,v in steps[0].items() if k not in ('op','op_id','op_version')})
    return op,entry
