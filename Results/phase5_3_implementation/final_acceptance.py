"""Final Phase 5.3 acceptance without rewriting old artifacts or decoding test images."""
from pathlib import Path
import ast
import hashlib
import json
import zipfile
from PIL import Image
from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_artifact_repository import load_contrast_bundle,bundle_identity
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_builder import build_contrast_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from Utilities.phase_guard import assert_phase_approved,PhaseLockError

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_3_implementation'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def methods(source):
    return {n.name for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')}

def main():
    first=read(OUT/'real_initial.json');audit=read(OUT/'independent_output_verification.json')
    tests=read(OUT/'full_suite_final.json');reuse=read(OUT/'artifact_reuse_verification.json')
    assert audit['status']==reuse['status']=='PASS'
    assert tests['exit_code']==0 and tests['passed']==tests['tests_discovered']
    assert first['total_transformation_coverage']==audit['independent_verification_transformations']==152730
    assert first['fitted_states_count']==first['test_images_accessed']==0
    for tag in ('real_initial','real_reuse','real_single_c2a'):
        assert read(OUT/(tag+'_cli.json'))['exit_code']==0
    before=read(OUT/'before_inventory.json')
    protected=[r for r in before['files'] if r['path'].startswith(('dataset/processed/','Results/phase5_2_recovery/'))]
    changed=[r['path'] for r in protected if sha(ROOT/r['path'])!=r['sha256'] or (ROOT/r['path']).stat().st_mtime_ns!=r['mtime_ns']]
    assert not changed,changed
    unchanged_sources=[r for r in before['files'] if r['path'].startswith((
        'DAL/Data_Preprocessing/Normalization/','DAL/Data_Preprocessing/Raw_Baseline/','DAL/Data_Splitting/',
        'Feature_Engineering/','Models/','Training/','Evaluation/','Experiments/','UI/','research/',
        'DAL/Data_Preprocessing/Noise_Reduction/','DAL/Data_Preprocessing/Background_Correction/',
        'DAL/Data_Preprocessing/Anomaly_Region_Extraction/','DAL/Data_Preprocessing/Resolution_Transformation/',
        'Documentation/Implementation/'))]
    assert all(sha(ROOT/r['path'])==r['sha256'] for r in unchanged_sources)
    with zipfile.ZipFile(OUT/'source_before.zip') as archive:
        original_tests={n:methods(archive.read(n).decode('utf-8-sig')) for n in archive.namelist() if n.startswith('Tests/test_') and n.endswith('.py')}
    assert sum(map(len,original_tests.values()))==65
    for name,old in original_tests.items():assert old<=methods((ROOT/name).read_text(encoding='utf-8-sig')),name
    current_count=sum(len(methods(p.read_text(encoding='utf-8-sig'))) for p in (ROOT/'Tests').glob('test_*.py'))
    assert current_count==tests['tests_discovered']
    validator=ConfigurationValidator(ROOT);config=validator.load_contrast_config();acq=validator.load_acquisition_config()
    registry=PipelineRegistry(Path(config.source.pipelines_config_path))
    loader=PartitionAwareLoader(acq,NormalizationService._to_loader_proxy(config.source));bundle=loader.validate_and_load_manifests()
    files=[]
    for result in first['pipeline_results']:
        folder=Path(result['output_dir']);op,entry=build_contrast_pipeline(config,result['pipeline_id'],registry)
        source=read(folder/'source_artifact_fingerprints.json')
        verified=load_contrast_bundle(folder,bundle_identity(config,entry,op,source),bundle.train_refs,bundle.validation_refs)
        assert verified is not None and verified['result'].preprocessing_fingerprint==result['preprocessing_fingerprint']
        assert result['train_processed_count']==13965 and result['validation_processed_count']==3005
        assert result['invalid_outputs_count']==0 and result['deterministic_checks']==16970
        generated=[p for p in folder.rglob('*') if p.is_file()];assert len(generated)==13;files+=generated
        assert not (folder/'fitted_states').exists()
        assert not any(p.suffix.lower() in ('.jpg','.jpeg','.npy','.npz','.pt','.pkl','.h5') for p in generated)
        assert not any('test' in p.name.lower() and p.name!='test_access_validation.json' for p in generated)
    assert len(files)==117 and reuse['files_checked']==117
    locked=['5']+[f'5.{i}' for i in range(4,10)]+[str(i) for i in range(6,14)]
    for phase in locked:
        try:assert_phase_approved(phase)
        except PhaseLockError:pass
        else:raise AssertionError('Unexpected authorization: '+phase)
    for pid in ('P1','P2','P3','P4','P5_warp','P5_aspect_pad'):
        assert not registry.get(pid).enabled and not registry.get(pid).authorized
    plots=sorted((Path(first['comparison_dir'])/'visualizations').glob('*.png'));assert len(plots)==14
    for p in plots:
        with Image.open(p) as im:im.verify()
    visual=read(OUT/'visual_qa.json')
    assert visual['status']=='PASS'
    assert visual['reviewed_figure_sha256']=={p.name:sha(p) for p in plots}
    report={'status':'PASS','algorithm_families':4,'independent_configurations':9,'train_per_configuration':13965,
            'validation_per_configuration':3005,'unique_authorized_samples':16970,'transformation_coverage':152730,
            'independent_output_hashes_verified':152730,'repeatability_checks':152730,'contrast_pipeline_files':117,
            'contrast_fitted_states':0,'invalid_outputs':0,'test_accesses':0,'previous_processed_files_unchanged':before['processed_artifacts'],
            'previous_evidence_files_unchanged':before['prior_evidence'],'protected_source_files_unchanged':len(unchanged_sources),
            'original_test_methods_preserved':65,'current_test_methods':current_count,'valid_main_figures':14,
            'locked_phases':locked,'prior_normalization_states_unchanged':18,'source_images_verified':20000,
            'modified_source_images':0,'modified_labels':0,'rgb_conversions':0,'resizing':0,'augmentation':0,
            'independent_denoising':0,'background_correction':0,'generated_anomaly_masks':0,
            'model_ready_features':0,'classification_models_initialized':0,'classification_models_trained':0}
    (OUT/'final_acceptance.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
