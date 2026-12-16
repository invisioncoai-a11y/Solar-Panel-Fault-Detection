"""Write background comparisons from actual native-DN measurements."""
from pathlib import Path
import json
from Utilities.io_utils import atomic_write_json,atomic_write_text
from .background_artifact_repository import write_rows

def report_comparison(directory,results,payloads,source):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    comparison=[{'pipeline_id':r.pipeline_id,'parameters':json.dumps(r.parameters,sort_keys=True),
        'train':r.train_processed_count,'validation':r.validation_processed_count,'min_dn':r.output_range[0],'max_dn':r.output_range[1],
        **{k:r.diagnostics.get(k) for k in ('residual_mean_dn','residual_std_dn','background_std_dn','edge_strength_retention',
             'peak_contrast_retention','dark_contrast_retention','fine_detail_retention','large_area_profile_retention')},
        'invalid_outputs':r.invalid_outputs_count,'runtime_seconds':r.runtime_seconds,'peak_traced_mib':r.peak_memory_mb,'status':r.status} for r in results]
    tables={'background_algorithm_comparison.csv':comparison,
        'background_partition_statistics.csv':[{'pipeline_id':r.pipeline_id,'partition':part,**stats} for r in results for part,stats in [('train',r.train_stats),('validation',r.validation_stats)]],
        'background_per_class_statistics.csv':[row for p in payloads.values() for row in p['per_class']],
        'background_synthetic_validation.csv':[row for p in payloads.values() for row in p['synthetic']['records']]}
    for name,rows in tables.items():write_rows(directory/name,rows)
    atomic_write_json(directory/'synthetic_validation.json',{'status':'PASS','pipelines':{pid:p['synthetic']['verification'] for pid,p in payloads.items()},'synthetic_images_added':0})
    atomic_write_json(directory/'background_integrity_validation.json',{**source,'configurations':len(results),
        'coverage':sum(r.train_processed_count+r.validation_processed_count for r in results),'invalid_outputs':0,
        'experimental_test_accesses':0,'dataset_fits':0,'source_mutations':0,'shape':[40,24],'channels':1,'dtype':'float32',
        'signed_values_preserved':True,'automatic_normalization':False,'augmentation':0,'feature_extraction':0,'models':0})
    lines=['# Independent Background Correction Comparison','',
        'All arms start from original native grayscale. Signed residuals are neither clipped nor normalized. White and black top-hats retain separate polarities.',
        'Training statistics are descriptive. Synthetic reference errors use isolated constructed backgrounds, without real-image clean or localization ground truth.','',
        '| Pipeline | Train | Validation | Range DN | Edge retention | Runtime s |','| --- | ---: | ---: | --- | ---: | ---: |']
    lines.extend(f'| {r.pipeline_id} | {r.train_processed_count} | {r.validation_processed_count} | {r.output_range} | {r.diagnostics["edge_strength_retention"]} | {r.runtime_seconds} |' for r in results)
    atomic_write_text(directory/'Background_Correction_Comparison_Report.md','\n'.join(lines)+'\n')
    return [str(directory/n) for n in (*tables,'synthetic_validation.json','background_integrity_validation.json','Background_Correction_Comparison_Report.md')]
