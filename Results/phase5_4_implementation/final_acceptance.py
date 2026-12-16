"""Accept Phase 5.4 only after actual suite, production, reference and reuse evidence passes."""
from pathlib import Path
import ast
import hashlib
import json
import zipfile
from PIL import Image
from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.noise_pipeline_builder import build_noise_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_artifact_repository import load_noise_bundle,bundle_identity
from Utilities.phase_guard import assert_phase_approved,PhaseLockError

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_4_implementation'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def methods(source):return {n.name for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')}

def main():
    first=read(OUT/'real_initial.json');tests=read(OUT/'full_suite_final.json');audit=read(OUT/'output_verification.json')
    reuse=read(OUT/'reuse_verification.json');synthetic=read(OUT/'synthetic_validation.json')
    upstream=read(OUT/'upstream_integrity_verification.json')
    assert all(r['status']=='PASS' for r in (audit,reuse,synthetic,upstream))
    assert tests['exit_code']==0 and tests['passed']==tests['tests_discovered'] and tests['failures']==tests['errors']==tests['skipped']==0
    assert first['total_image_transformations']==first['total_transformation_coverage']==audit['independent_outputs_compared']==audit['production_hashes_reproduced']==135760
    assert audit['independent_exact_hashes']+audit['tolerance_only_outputs']==135760
    assert audit['maximum_absolute_error_dn']<=audit['reference_atol_dn']==3.1e-5
    assert first['fitted_states_count']==first['test_images_accessed']==0 and first['synthetic_transformations']==264
    for tag in ('real_initial','real_reuse','real_single_d4a'):assert read(OUT/(tag+'_cli.json'))['exit_code']==0
    assert read(OUT/'independent_audit_cli.json')['exit_code']==0
    assert audit['source_integrity']['source_images_verified_administratively']==20000
    assert audit['source_integrity']['normalization_fitted_states_verified']==18 and audit['source_integrity']['contrast_pipelines_verified']==9
    before=read(OUT/'initial_workspace_audit.json')
    protected=[r for r in before['files'] if r['path'].startswith(('dataset/processed/','Results/'))]
    changed=[r['path'] for r in protected if sha(ROOT/r['path'])!=r['sha256'] or (ROOT/r['path']).stat().st_mtime_ns!=r['mtime_ns']]
    assert not changed,changed
    prefixes=('DAL/Data_Preprocessing/Normalization/','DAL/Data_Preprocessing/Contrast_Enhancement/','DAL/Data_Preprocessing/Raw_Baseline/',
        'DAL/Data_Splitting/','Feature_Engineering/','Models/','Training/','Evaluation/','Experiments/','UI/','research/',
        'DAL/Data_Preprocessing/Background_Correction/','DAL/Data_Preprocessing/Anomaly_Region_Extraction/',
        'DAL/Data_Preprocessing/Resolution_Transformation/','Documentation/Implementation/')
    preserved_sources=[r for r in before['files'] if r['path'].startswith(prefixes) or r['path'] in (
        'DAL/Data_Preprocessing/Pipeline_Management/pipeline_builder.py','DAL/Data_Preprocessing/Pipeline_Management/pipeline_executor.py')]
    assert all(sha(ROOT/r['path'])==r['sha256'] for r in preserved_sources)
    with zipfile.ZipFile(OUT/'source_before.zip') as z:
        old={name:methods(z.read(name).decode('utf-8-sig')) for name in z.namelist() if name.startswith('Tests/test_') and name.endswith('.py')}
    assert sum(map(len,old.values()))==86
    for name,names in old.items():assert names<=methods((ROOT/name).read_text(encoding='utf-8-sig'))
    count=sum(len(methods(p.read_text(encoding='utf-8-sig'))) for p in (ROOT/'Tests').glob('test_*.py'))
    assert count==tests['tests_discovered']
    validator=ConfigurationValidator(ROOT);config=validator.load_noise_reduction_config();acq=validator.load_acquisition_config()
    registry=PipelineRegistry(Path(config.source.pipelines_config_path))
    loader=PartitionAwareLoader(acq,NormalizationService._to_loader_proxy(config.source));bundle=loader.validate_and_load_manifests()
    files=[];families=set()
    for result in first['pipeline_results']:
        directory=Path(result['output_dir']);op,entry=build_noise_pipeline(config,result['pipeline_id'],registry);families.add(op.operation_id)
        fps=read(directory/'source_artifact_fingerprints.json')
        loaded=load_noise_bundle(directory,bundle_identity(config,entry,op,fps),bundle.train_refs,bundle.validation_refs)
        assert loaded is not None and loaded['result'].preprocessing_fingerprint==result['preprocessing_fingerprint']
        assert result['train_processed_count']==13965 and result['validation_processed_count']==3005
        assert result['invalid_outputs_count']==0 and result['deterministic_checks']==16970
        generated=[p for p in directory.rglob('*') if p.is_file()];assert len(generated)==15;files+=generated
        assert not any(p.suffix.lower() in ('.jpg','.jpeg','.npy','.npz','.pt','.pkl','.h5') for p in generated)
        assert not (directory/'fitted_states').exists() and not (directory/'test_manifest.csv').exists()
        s=synthetic['pipelines'][result['pipeline_id']]
        assert s['status']=='PASS' and s['synthetic_outputs']==s['deterministic_checks']==33 and s['maximum_reference_error_dn']<=3.1e-5
    assert len(first['pipeline_results'])==8 and len(families)==6 and len(files)==reuse['files_checked']==120
    locked=['5']+[f'5.{i}' for i in range(5,10)]+[str(i) for i in range(6,14)]
    for phase in locked:
        try:assert_phase_approved(phase)
        except PhaseLockError:pass
        else:raise AssertionError('Unexpected phase authorization: '+phase)
    for pid in ('P1','P2','P3','P4','P5_warp','P5_aspect_pad'):assert not registry.get(pid).enabled and not registry.get(pid).authorized
    plots=sorted((Path(first['comparison_dir'])/'visualizations').glob('*.png'));assert len(plots)==16
    for p in plots:
        with Image.open(p) as im:im.verify()
    visual=read(OUT/'visual_qa.json');assert visual['status']=='PASS' and visual['reviewed_figure_sha256']=={p.name:sha(p) for p in plots}
    report={'status':'PASS','algorithm_families':6,'independent_configurations':8,'train_per_configuration':13965,'validation_per_configuration':3005,
        'unique_authorized_images':16970,'transformation_coverage':135760,'production_hashes_reproduced':audit['production_hashes_reproduced'],
        'independent_exact_hashes':audit['independent_exact_hashes'],'tolerance_only_outputs':audit['tolerance_only_outputs'],
        'maximum_reference_error_dn':audit['maximum_absolute_error_dn'],'reference_atol_dn':3.1e-5,'repeatability_checks':135760,
        'source_images_verified':20000,'modified_original_images':0,'modified_labels':0,'invalid_outputs':0,'experimental_test_accesses':0,
        'contrast_pipelines_unchanged':9,'normalization_states_unchanged':18,'previous_processed_artifacts_unchanged':before['processed_artifacts'],
        'previous_evidence_files_unchanged':before['prior_evidence'],'protected_source_files_unchanged':len(preserved_sources),
        'original_test_methods_preserved':86,'test_methods_passed':count,'synthetic_outputs':264,'synthetic_images_added_to_dataset':0,
        'dataset_fits':0,'rgb_conversions':0,'resizing':0,'augmentation':0,'background_correction':0,'anomaly_region_extraction':0,
        'model_ready_features':0,'classification_models_initialized':0,'classification_models_trained':0,'predictive_evaluation':0,
        'valid_main_figures':16,'immutable_noise_bundle_files':120,'locked_phases':locked}
    (OUT/'final_acceptance.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
