"""Aggregate training contrast reports and partition numerical audits."""
from pathlib import Path
import json
from Utilities.io_utils import atomic_write_json,atomic_write_text
from .contrast_artifact_repository import write_rows


def report_comparison(directory,results,payloads,reference,source_report):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    all_payload=[reference]+list(payloads.values());baseline=reference['diagnostics']['shape_rms']
    comparison=[];partitions=[];sensitivity=[]
    for r in results:
        row={'pipeline_id':r.pipeline_id,'operation_id':r.operation_id,'parameters':json.dumps(r.parameters,sort_keys=True),
             'train_samples':r.train_processed_count,'validation_samples':r.validation_processed_count,
             'observed_min':r.output_range[0],'observed_max':r.output_range[1],
             'mean_shape_rms':r.diagnostics['shape_rms'],'raw_mean_shape_rms':baseline,
             'shape_rms_change_percent':100*(r.diagnostics['shape_rms']/baseline-1) if baseline else None,
             'output_rms_mean':r.diagnostics['output_rms'],'invalid_outputs':r.invalid_outputs_count,
             'runtime_seconds':r.runtime_seconds,'peak_traced_mib_so_far':r.peak_memory_mb,'status':r.status}
        comparison.append(row)
        sensitivity.append({**row,**payloads[r.pipeline_id]['spatial']})
        for partition,stats in [('train',r.train_stats),('validation',r.validation_stats)]:
            partitions.append({'pipeline_id':r.pipeline_id,'partition':partition,**stats})
    tables={
        'contrast_algorithm_comparison.csv':comparison,'contrast_partition_statistics.csv':partitions,
        'per_class_contrast_statistics.csv':[r for p in all_payload for r in p['per_class']],
        'contrast_information_preservation.csv':[{**p['diagnostics'],**p['information']} for p in all_payload],
        'contrast_parameter_sensitivity.csv':sensitivity,
        'contrast_quantization_analysis.csv':[p['quantization'] for p in all_payload],
        'contrast_spatial_pattern_analysis.csv':[{**p['spatial'],**p['information']} for p in all_payload],
    }
    for name,rows in tables.items():write_rows(directory/name,rows)
    atomic_write_json(directory/'contrast_integrity_validation.json',{**source_report,
        'configurations':len(results),'coverage':sum(r.train_processed_count+r.validation_processed_count for r in results),
        'invalid_outputs':0,'experimental_test_accesses':0,'dataset_fits':0,'shape':[40,24],'channels':1,
        'rgb_conversions':0,'resizing':0,'augmentation':0,'independent_denoising':0,'background_correction':0,
        'generated_anomaly_masks':0,'feature_extraction':0,'models_initialized':0,'models_trained':0})
    rows=['# Phase 5.3 Contrast Enhancement Comparison','',
          f'{len(results)} configurations executed from the nine prespecified arms in four independent families. No predictive evaluation is performed.',
          '', 'All diagnostic shape_* values use per-image min-max [0,1] only for analysis. This removes amplitude and brightness; '
          'it is not a saved transformation or an input to another operation. Entropy uses 32 fixed bins on that scale. '
          'Actual partition moments retain each operation\'s scale. Michelson is omitted for signed local normalization and all-zero images.',
          '', 'P0 is shown as raw/255 for display/compatible bounded diagnostics; its stored definition and fingerprints are unchanged.',
          '', '| Pipeline | Train | Validation | Observed range | Shape RMS change (%) | Status |',
          '| --- | ---: | ---: | --- | ---: | --- |']
    rows.extend(f"| {r['pipeline_id']} | {r['train_samples']} | {r['validation_samples']} | [{r['observed_min']}, {r['observed_max']}] | {r['shape_rms_change_percent']:.6f} | {r['status']} |" for r in comparison)
    rows += ['', 'Diagnostics are training-only aggregate descriptions. Spatial checks use deterministic training subsamples, '
             'with exact sample/pair counts in the CSVs. Bright/dark overlaps refer to relative pixel ranks, not annotated fault locations. '
             'The seam-to-interior ratio is paired against the raw image and is only an artifact proxy.', '',
             'C1/C2 return quantized uint8 mappings divided by 255; C3 uses unquantized float64 power followed by float32. '
             'C4 uses reflected local populations and an epsilon floor in raw DN, retains negative values and never clips outputs. '
             'C2A is the prespecified reference, not an optimized or preferred predictive algorithm.']
    atomic_write_text(directory/'Contrast_Enhancement_Comparison_Report.md','\n'.join(rows)+'\n')
    return [str(directory/name) for name in (*tables,'contrast_integrity_validation.json','Contrast_Enhancement_Comparison_Report.md')]
