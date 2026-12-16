"""Aggregate contrast/pattern diagnostics using training images only."""
import numpy as np
from .contrast_metrics import image_contrast_metrics,MetricAccumulator
from DAL.Data_Preprocessing.Normalization.normalization_statistics import (
    compute_domain_information_preservation,
)


def analyze_training(pid,raw,outputs,refs,config,low_contrast_ids,operation=None):
    bounded=operation is None or operation.operation_name!='local_contrast_norm'
    aggregate=MetricAccumulator();by_class={};low=MetricAccumulator()
    for i,(x,y,ref) in enumerate(zip(raw,outputs,refs)):
        metrics=image_contrast_metrics(x,y,bounded)
        aggregate.add(metrics)
        by_class.setdefault(ref.original_class_name,MetricAccumulator()).add(metrics)
        if i in low_contrast_ids: low.add(metrics)
    row={'pipeline_id':pid,**aggregate.summary(),
         'analysis_scale':'per-image min-max [0,1] for shape_* metrics; native operation scale for output_*',
         'low_contrast_samples':low.count,'low_contrast_shape_rms':low.summary().get('shape_rms',0.),
         'low_contrast_output_rms':low.summary().get('output_rms',0.)}
    # Reuse the Phase 5.2 order/overlap/profile diagnostic. Bound sample size before calling.
    stride=max(1,int(np.ceil(len(raw)/config.diagnostics['spatial_max_samples'])))
    selected=np.arange(0,len(raw),stride)
    info=compute_domain_information_preservation(pid,raw[selected],outputs[selected])
    info['train_samples_evaluated']=len(raw)
    info['sampling']='deterministic canonical training order stride; no validation/test'
    info['between_image_mean_std']=row['between_image_mean_std']
    # Seam proxy is paired with raw at the same boundaries; it does not prove an artifact.
    spatial={'pipeline_id':pid,'samples':len(selected)}
    if operation is not None and operation.operation_name=='clahe':
        gx,gy=operation.params['tile_grid'];tw,th=operation.geometry['tile_pixels_wh']
        for name,batch in [('raw',raw[selected].astype(np.float64)/255),('output',outputs[selected].astype(np.float64))]:
            dx=np.abs(np.diff(batch,axis=2));dy=np.abs(np.diff(batch,axis=1))
            xs=[i*tw-1 for i in range(1,gx) if i*tw<24];ys=[i*th-1 for i in range(1,gy) if i*th<40]
            boundary=np.concatenate([dx[:,:,xs].ravel(),dy[:,ys,:].ravel()])
            inner=np.concatenate([np.delete(dx,xs,axis=2).ravel(),np.delete(dy,ys,axis=1).ravel()])
            spatial[name+'_boundary_jump']=float(boundary.mean())
            spatial[name+'_nonboundary_jump']=float(inner.mean())
            spatial[name+'_boundary_ratio']=float(boundary.mean()/inner.mean()) if inner.mean()>0 else None
        spatial.update(operation.geometry)
    quant={'pipeline_id':pid,'mean_input_unique_levels':row['input_unique_levels'],
           'mean_output_unique_levels':row['output_unique_levels'],
           'local_distinct_pairs':info['local_distinct_pairs'],'new_local_ties':info['local_rank_ties_created'],
           'local_order_reversals':info['local_rank_inversions'],
           'integer_quantization':operation is not None and operation.operation_name in ('hist_eq','clahe'),
           'quantization_step':1/255 if operation is not None and operation.operation_name in ('hist_eq','clahe') else None}
    classes=[{'pipeline_id':pid,'class_name':name,**acc.summary()} for name,acc in sorted(by_class.items())]
    return {'diagnostics':row,'information':info,'quantization':quant,'spatial':spatial,'per_class':classes}
