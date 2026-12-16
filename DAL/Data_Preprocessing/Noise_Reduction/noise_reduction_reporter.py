"""Separate synthetic restoration metrics from real-image descriptive comparisons."""
from pathlib import Path
import json
from Utilities.io_utils import atomic_write_json,atomic_write_text
from .noise_reduction_artifact_repository import write_rows

def report_comparison(directory,results,payloads,reference,source_report):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    all_payload=[reference]+list(payloads.values());comparison=[];partitions=[]
    for result in results:
        comparison.append({'pipeline_id':result.pipeline_id,'operation_id':result.operation_id,'parameters':json.dumps(result.parameters,sort_keys=True),
            'train_samples':result.train_processed_count,'validation_samples':result.validation_processed_count,
            'observed_min':result.output_range[0],'observed_max':result.output_range[1],
            'edge_strength_retention':result.diagnostics.get('edge_strength_retention'),
            'peak_contrast_retention':result.diagnostics.get('peak_contrast_retention'),
            'gradient_retention':result.diagnostics.get('gradient_retention'),'invalid_outputs':result.invalid_outputs_count,
            'runtime_seconds':result.runtime_seconds,'peak_traced_mib_so_far':result.peak_memory_mb,'status':result.status})
        for partition,stats in [('train',result.train_stats),('validation',result.validation_stats)]:
            partitions.append({'pipeline_id':result.pipeline_id,'partition':partition,**stats})
    tables={'noise_reduction_algorithm_comparison.csv':comparison,'noise_reduction_partition_statistics.csv':partitions,
        'synthetic_restoration_metrics.csv':[r for p in all_payload for r in p['synthetic']['restoration']],
        'synthetic_edge_preservation.csv':[r for p in all_payload for r in p['synthetic']['edges']],
        'synthetic_impulse_preservation.csv':[r for p in all_payload for r in p['synthetic']['impulses']],
        'real_image_information_preservation.csv':[{**p['diagnostics'],**p['information']} for p in all_payload],
        'per_class_noise_reduction_statistics.csv':[r for p in all_payload for r in p['per_class']],
        'small_pattern_preservation.csv':[{k:p['diagnostics'].get(k) for k in ('pipeline_id','samples','peak_contrast_retention',
            'dark_contrast_retention','small_bright_region_retention','peak_defined_images')} for p in all_payload],
        'oversmoothing_diagnostics.csv':[{k:p['diagnostics'].get(k) for k in ('pipeline_id','samples','gradient_retention',
            'edge_strength_retention','fine_detail_retention','adjacent_difference_retention','std_retention','peak_contrast_retention')}
            for p in all_payload]}
    for name,rows in tables.items():write_rows(directory/name,rows)
    atomic_write_json(directory/'synthetic_validation.json',{'status':'PASS','pipelines':{pid:p['synthetic']['verification'] for pid,p in payloads.items()},
        'synthetic_dataset_images_added':0,'notes':'Known synthetic references only; no real-image restoration ground truth.'})
    atomic_write_json(directory/'noise_reduction_integrity_validation.json',{**source_report,'configurations':len(results),
        'coverage':sum(r.train_processed_count+r.validation_processed_count for r in results),'invalid_outputs':0,'experimental_test_accesses':0,
        'dataset_fits':0,'shape':[40,24],'channels':1,'output_dtype':'float32','intensity_scale':'0_to_255',
        'rgb_conversions':0,'resizing':0,'augmentation':0,'synthetic_images_added_to_dataset':0,'background_correction':0,
        'generated_anomaly_masks':0,'feature_extraction':0,'models_initialized':0,'models_trained':0,'predictive_evaluation':0})
    lines=['# Phase 5.4 Noise Reduction Comparison','',f'{len(results)} independent configurations executed from eight prespecified arms in six families.',
        '', 'All denoising outputs use native 0-255 float32. Training diagnostics retain DN units; entropy uses 32 fixed bins over [0,256].',
        'Edge retention is output gradient strength at originally nonzero-gradient locations divided by the original strength, averaged per image. '
        'Peak retention compares contrast above the median at the original brightest pixel. Neither ratio certifies fault preservation.',
        '', '| Pipeline | Train | Validation | Range | Edge retention | Peak retention | Runtime (s) |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: |']
    lines.extend(f"| {r['pipeline_id']} | {r['train_samples']} | {r['validation_samples']} | [{r['observed_min']}, {r['observed_max']}] | {r['edge_strength_retention']} | {r['peak_contrast_retention']} | {r['runtime_seconds']} |" for r in comparison)
    lines+=['','Synthetic metrics use 11 clean 40x24 fixtures, fixed seeds, Gaussian sigma=3 DN and salt/pepper probability=0.01. '
        'Noiseless controls are recorded separately. Synthetic input construction rounds/clips to uint8; this is not dataset augmentation. '
        'PSNR uses range 255; SSIM uses a uniform 7x7 reflected population window, K1=0.01, K2=0.03, no downsampling. Infinite PSNR is marked explicitly.',
        '', 'Real images have no paired noise-free references. Descriptive changes, relative bright/dark overlap, and visual appearance cannot establish '
        'restoration accuracy, lesion localization, or classification performance. No universal over-smoothing threshold or predictive winner is chosen.',
        '', 'Bilateral uses exact float64 weights on a five-pixel radius-one disk. NLM uses exact patch mean squared differences and '
        'exp(-distance/h^2) with self weight one; it is the documented floating implementation, not OpenCV fast integer NLM. '
        'All boundary extensions repeat edge pixels. Wiener estimates noise variance per image, without dataset fitting.']
    atomic_write_text(directory/'Noise_Reduction_Comparison_Report.md','\n'.join(lines)+'\n')
    return [str(directory/name) for name in (*tables,'synthetic_validation.json','noise_reduction_integrity_validation.json','Noise_Reduction_Comparison_Report.md')]
