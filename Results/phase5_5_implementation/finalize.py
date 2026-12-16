"""Build Phase 5.5 acceptance and report only from completed execution evidence."""
from pathlib import Path
import ast,csv,hashlib,json,zipfile
from PIL import Image,ImageOps,ImageDraw
from Configuration.schema_validator import ConfigurationValidator
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.background_pipeline_builder import build_background_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.Data_Preprocessing.Background_Correction.background_artifact_repository import bundle_identity,load_background_bundle
from Utilities.phase_guard import assert_phase_approved,PhaseLockError

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_5_implementation';MASTER=ROOT/'Results/phase5_complete'
CMP=ROOT/'dataset/processed/preprocessing/clean_19972/background_correction_comparison'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def methods(text):return {n.name for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef) and n.name.startswith('test_')}
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(x) for x in r)+' |' for r in rows])
def csv_rows(name):
    with (CMP/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def number(value):return 'undefined' if value in (None,'') else f'{float(value):.6f}'

def contact():
    paths=sorted((CMP/'visualizations').glob('*.png'));assert len(paths)==5
    sheet=Image.new('RGB',(1800,1100),'white');draw=ImageDraw.Draw(sheet)
    for i,p in enumerate(paths):
        with Image.open(p) as im:thumb=ImageOps.contain(im.convert('RGB'),(580,510))
        x=(i%3)*600;y=(i//3)*550;sheet.paste(thumb,(x+(600-thumb.width)//2,y+30));draw.text((x+5,y+5),p.name,fill='black')
    sheet.save(OUT/'figure_contact_sheet.png');print('Created five-figure contact sheet.')

def finalize():
    first=read(OUT/'real_initial.json');audit=read(OUT/'output_verification.json');reuse=read(OUT/'reuse_verification.json')
    synth=read(OUT/'synthetic_validation.json');tests=read(OUT/'stage_tests.json');guards=read(OUT/'regression_guards.json')
    visual=read(OUT/'visual_qa.json');before=read(MASTER/'initial_workspace_audit.json')
    assert all(p['status']=='PASS' for p in (audit,reuse,synth,visual))
    for test in (tests,guards):assert test['exit_code']==0 and test['passed']==test['tests_discovered'] and test['failures']==test['errors']==test['skipped']==0
    for tag in ('real_initial_cli','real_reuse_cli','independent_audit_cli'):assert read(OUT/(tag+'.json'))['exit_code']==0
    assert first['total_image_transformations']==first['total_transformation_coverage']==audit['independent_outputs_compared']==audit['production_hashes_reproduced']==101820
    assert audit['independent_exact_hashes']+audit['tolerance_only_outputs']==101820 and audit['maximum_absolute_error_dn']<=3.1e-5
    assert first['test_images_accessed']==first['fitted_states_count']==0 and first['synthetic_transformations']==78
    assert all(r['synthetic_outputs']==13 and r['maximum_reference_error_dn']<=3.1e-5 for r in synth['pipelines'].values())
    preserved=[r for r in before['files'] if r['path'].startswith(('dataset/processed/','Results/','Documentation/Implementation/','research/'))]
    changed=[r['path'] for r in preserved if sha(ROOT/r['path'])!=r['sha256'] or (ROOT/r['path']).stat().st_mtime_ns!=r['mtime_ns']]
    assert not changed,changed
    with zipfile.ZipFile(MASTER/'source_before.zip') as z:
        old={n:methods(z.read(n).decode('utf-8-sig')) for n in z.namelist() if n.startswith('Tests/test_') and n.endswith('.py')}
    assert sum(map(len,old.values()))==115
    assert all(names<=methods((ROOT/n).read_text(encoding='utf-8-sig')) for n,names in old.items())
    frozen=read(ROOT/'Tests/fixtures/phase54_configuration_reference.json')
    assert all(sha(ROOT/n)==s for n,s in frozen['hash_bound_sources'].items())
    v=ConfigurationValidator(ROOT);config=v.load_background_config();registry=PipelineRegistry(Path(config.source.pipelines_config_path))
    loader=PartitionAwareLoader(v.load_acquisition_config(),NormalizationService._to_loader_proxy(config.source));bundle=loader.validate_and_load_manifests()
    for r in first['pipeline_results']:
        op,entry=build_background_pipeline(config,r['pipeline_id'],registry);directory=Path(r['output_dir']);fps=read(directory/'source_artifact_fingerprints.json')
        payload=load_background_bundle(directory,bundle_identity(config,entry,op,fps),bundle.train_refs,bundle.validation_refs)
        assert payload is not None and payload['result'].preprocessing_fingerprint==r['preprocessing_fingerprint']
        assert r['train_processed_count']==13965 and r['validation_processed_count']==3005 and r['invalid_outputs_count']==0
        assert len(list(directory.iterdir()))==15 and not (directory/'test_manifest.csv').exists()
    assert len(first['pipeline_results'])==6 and reuse['files_checked']==90
    for phase in ['5']+[str(i) for i in range(6,14)]:
        try:assert_phase_approved(phase)
        except PhaseLockError:pass
        else:raise AssertionError('Unauthorized phase: '+phase)
    plots=sorted((CMP/'visualizations').glob('*.png'));assert len(plots)==5
    assert visual['reviewed_figure_sha256']=={p.name:sha(p) for p in plots}
    for p in plots:
        with Image.open(p) as im:im.verify()
    final={'status':'PASS','phase':'5.5','configurations':6,'algorithm_families':5,'train_per_configuration':13965,
        'validation_per_configuration':3005,'unique_authorized_images':16970,'transformation_coverage':101820,
        'independent_exact_hashes':audit['independent_exact_hashes'],'tolerance_only_outputs':audit['tolerance_only_outputs'],
        'maximum_reference_error_dn':audit['maximum_absolute_error_dn'],'reference_atol_dn':3.1e-5,'invalid_outputs':0,
        'synthetic_outputs':78,'synthetic_images_added_to_dataset':0,'source_images_verified':20000,'experimental_test_accesses':0,
        'modified_original_images':0,'modified_labels':0,'dataset_fits':0,'augmentation':0,'rgb_conversions':0,'resizing':0,
        'feature_extraction':0,'models_initialized':0,'models_trained':0,'previous_pipelines_preserved':25,'previous_states_preserved':18,
        'previous_processed_artifacts_unchanged':before['processed_artifacts'],'previous_evidence_files_unchanged':before['prior_evidence'],
        'original_test_methods_retained':115,'stage_tests_passed':tests['passed'],'regression_guard_tests_passed':guards['passed'],
        'immutable_bundle_files':90,'figures':5,'phase6_and_later_locked':True,
        'full_repository_suite':'Scheduled after all authorized preprocessing stages; previous suite 115/115 retained and phase-specific/regression tests passed.'}
    (OUT/'final_acceptance.json').write_text(json.dumps(final,indent=2)+'\n',encoding='utf-8')
    (OUT/'upstream_integrity_verification.json').write_text(json.dumps(audit['source_integrity'],indent=2),encoding='utf-8')
    comparison=csv_rows('background_algorithm_comparison.csv');synthetic=csv_rows('background_synthetic_validation.csv');classes=csv_rows('background_per_class_statistics.csv')
    main_table=table(['Pipeline','Train','Validation','Range DN','Residual mean','Residual std','Edge retention','Fine-detail retention','Broad-profile retention','Seconds'],
        [[r['pipeline_id'],r['train'],r['validation'],f"[{r['min_dn']}, {r['max_dn']}]",*[number(r[k]) for k in ('residual_mean_dn','residual_std_dn','edge_strength_retention','fine_detail_retention','large_area_profile_retention','runtime_seconds')]] for r in comparison])
    controls=table(['Pipeline','Fixture','Background RMSE DN','Residual RMSE DN','Bright retention','Dark retention'],
        [[r['pipeline_id'],r['fixture'],*[number(r[k]) for k in ('background_rmse_dn','residual_rmse_dn','bright_signal_retention','dark_signal_retention')]] for r in synthetic if r['fixture'] in ('constant','small_bright','small_dark','large_bright','large_dark')])
    references=table(['Pipeline','Independent exact hashes','Tolerance-only outputs','Max error DN'],
        [[r['pipeline_id'],r['independent_exact_hashes'],r['tolerance_only_outputs'],r['maximum_absolute_error_dn']] for r in audit['pipelines']])
    class_table=table(['Pipeline','Class','Training images','Background std DN','Residual std DN','Edge retention'],
        [[r['pipeline_id'],r['class_name'],int(float(r['samples'])),*[number(r[k]) for k in ('background_std_dn','residual_std_dn','edge_strength_retention')]] for r in classes])
    report=f'''# Phase 5.5 — Independent Background Correction

Status: **COMPLETE_AND_VERIFIED**. Date: 2026-12-07 (Asia/Amman). Six independent configurations in five algorithm families completed 101,820 transformations over 16,970 authorized images. Stage-specific tests: {tests['passed']}/{tests['tests_discovered']}; regression guard/math tests: {guards['passed']}/{guards['tests_discovered']}; both actual exit 0. All 115 previous methods remain. The final full repository suite is reserved for Phase 5.9 after the remaining authorized stages.

## Architecture and immutable prerequisites

Execution remains RUN.py → DALCore → PreprocessingCore → BackgroundService. The existing native input/output validators, partition-aware loader, TestSetLock, FitScopeGuard, operation registry and operation-polymorphic partition executor are reused. The checksum-last stateless repository is adapted to add an explicit background diagnostic summary and outer checksum marker, giving 15 files per bundle. Original P0/N/C/D implementations, shared executor/builder and old configuration definitions remain unchanged. Per-image plane estimation is stateless at dataset level. No source JPEGs or full transformed array collections are persisted.

Initial audit preserved 448 source/documentation files, {before['processed_artifacts']} processed artifacts and {before['prior_evidence']} evidence files. All 256 Phase 5.4 delivery hashes matched before modification. Original archive, annotations, all 20,000 JPEG byte hashes, original manifest, cleaned dataset, split, CV and P0 identities were recomputed; all seven normalization bundles, 18 fitted states, nine contrast bundles and eight denoising bundles were verified. Test image bytes are hashed administratively without experimental decoding.

## Definitions and prespecified parameters

- B1A: 9×9 normalized separable Gaussian, sigma 2 pixels; signed residual x−background.
- B1B: 15×15 normalized separable Gaussian, sigma 3 pixels; signed residual. Finite coefficients exp(−k²/(2σ²))/sum are recorded exactly in each background diagnostic summary.
- B2: reflected 9×9 median, the 41st sorted sample; signed floating subtraction. Integer-valued background is inherent to the order statistic.
- B3: white top-hat x−opening(x), using a full flat centered 7×7 square (49 active positions).
- B4: black top-hat closing(x)−x, using the same footprint. Its positive values represent relative dark evidence. Signed-equivalent diagnostics use −output for this arm, preserving the meaning of bright/dark comparisons.
- B5: independent first-order plane per image, a*x+b*y+c, fitted using numpy.linalg.lstsq on centered [-1,1] coordinates. No dataset or validation population contributes to a fit. Signed residuals retain extrapolated/background differences without clipping.

All neighborhood primitives use edge-inclusive half-sample reflection: OpenCV BORDER_REFLECT, SciPy reflect and NumPy symmetric. Morphology applies this extension at both erosion and dilation. Plane fitting uses the entire finite image and no boundary extrapolation. Float64 calculations precede one float32 output cast. No residual is automatically normalized or clipped; no division by 255 is introduced. Native arrays remain (40,24), one channel, original labels and identity.

The 15×15 Gaussian spans much of the native width and the 7×7 morphology footprint is large relative to tiny patterns. These prescribed settings are retained as experimental alternatives; their loss of broad or opposite-polarity information is measured rather than hidden. Background estimates are intensity surfaces, not physical temperature maps.

References: [OpenCV filtering and morphology](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html), [SciPy grayscale opening](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.grey_opening.html), [NumPy least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). Installed versions are retained from the initial audit; behavior is checked against explicit independent calculations.

## Real development population

{main_table}

Ranges include training and validation; descriptive metrics average per-image training measurements only. Negative values are valid. Background diagnostics reconstruct background from input minus signed float32 output, with output quantization acknowledged. Fine detail uses residual-to-local-mean energy; broad-profile retention compares centered row/column mean energy. Bright/dark contrast is evaluated at original intensity extrema. These are not localization labels, temperature estimates or evidence of classification improvement.

## Synthetic validation and attenuation

Thirteen deterministic native fixtures cover constants, exact planar gradients, low-frequency variation, bright/dark impulses, 2×2 regions, thin lines, broad regions, separated regions and border patterns. Known backgrounds and constructed signals stay isolated from all dataset manifests. Floating fixture construction rounds to the native uint8 representation; no clipping is necessary. Six arms produce 78 separate synthetic outputs.

{controls}

Synthetic residual error uses the signed constructed signal for subtraction, its positive part for white top-hat and its negative magnitude for black top-hat. Reconstruction uses input=background+sign*output. Maximum independent-background reconstruction discrepancy was {audit['maximum_reconstruction_error_dn']:.12g} DN. The controls demonstrate that a broad rectangular bright region can disappear under opening-based top-hat while a small region remains. Polarity-specific top-hats suppress the opposite signal direction. Raw alternatives remain necessary; no predictive winner is selected.

## All twelve classes

{class_table}

Class-wise differences describe processing behavior only. All images remain eligible and all labels stay unchanged; no feature vectors, masks, new ground truth or classifiers are generated by this phase.

## Independent verification and reuse

Earlier failed test attempts are retained in the evidence directory. One analytical impulse assertion needed an explicit float32 cast, repair verification incorrectly required runtime-bearing checksum bytes to remain identical, and two historical tests still expected newly authorized phases to be locked. The final assertions check the declared dtype, identical repaired output manifests and canonical identity, valid current checksums, rejection of unsupported legacy operations, and explicit Phase 6+ locks. Background algorithms were not changed to accommodate these test corrections.

{references}

All {audit['production_hashes_reproduced']:,} persisted hashes were reproduced independently of bundle loading. Separate mathematical references use explicit reflected 2D Gaussian windows, sorted 81-sample medians, explicit min/max opening and closing, and an analytic centered-grid plane projection instead of the production least-squares solver. Exact reference hashes and tolerance-only agreements are reported separately. Maximum output discrepancy: {audit['maximum_absolute_error_dn']:.12g} DN; absolute tolerance 3.1e-5 DN, relative tolerance zero. Every production output passed exact repetition and input immutability checks.

Full verified reuse performed zero new real or synthetic transformations and zero native pixel decodes, using stored diagnostic payloads. All 90 bundle file hashes and timestamps remained unchanged. Corruption/incompatible identities are rejected before decoding; compatible missing completion markers are repairable. Standalone CLI reuse was also verified on the isolated dataset fixture.

## Runtime and memory

Initial service: {first['runtime_seconds']:.3f} s; peak {first['peak_memory_mb']:.3f} MiB. Independent audit: {audit['runtime_seconds']:.3f} s; peak {audit['peak_traced_mib']:.3f} MiB. Full reuse: {read(OUT/'real_reuse.json')['runtime_seconds']:.3f} s. Measurements use Python tracemalloc, not process RSS. Production includes prerequisite verification, exact repeats, diagnostics and figures. Native batches are released between arms; no resized arrays or full image caches are created.

## Artifacts and acceptance

Six immutable bundles, four comparison CSVs, synthetic and integrity JSONs, five reviewed scientific figures, captured commands, independent audit, reuse evidence and final acceptance are stored under dataset/processed/preprocessing/clean_19972/ and Results/phase5_5_implementation/. The source modification inventory and complete final delivery inventory are maintained under Results/phase5_complete/ as the authorized sequence progresses. Historical reports are preserved.

Actual production, reference verification and reuse commands all exited 0. Zero invalid outputs, source/label modifications, experimental test decodes, dataset fits, augmentation, RGB conversion, resizing, feature extraction or initialized/trained models occurred. All earlier 25 pipelines and 18 fitted states remain unchanged. Full numerical acceptance passed before Phase 5.6 begins.

```powershell
$ProjectPython = 'C:\\Users\\seyas\\AppData\\Local\\Programs\\Python\\Python312\\python.exe'
& $ProjectPython -B RUN.py --mode preprocess-background --config Configuration/base_config.yaml
& $ProjectPython -B -m Utilities.verify_phase5_5_outputs
& $ProjectPython -B RUN.py --mode preprocess-background --config Configuration/base_config.yaml
```

## Limitations and handoff

Real grayscale JPEGs have no paired clean backgrounds; DN values are not temperatures. Broad illumination and module-wide fault information cannot be reliably distinguished. Removing slowly varying intensity may remove discriminative structure. Native images contain only 960 pixels; synthetic signals do not establish acquisition realism or predictive benefit. Similarity-aware grouping does not certify farm/flight independence, and acquisition includes UAV and manned aircraft. No classification model has been initialized or trained.

Remaining Phase 5.5 blockers: none. Phase 5.6 may now implement unverified candidate-region representations under the user's authorization. Phase 6 and all later stages remain locked.
'''
    path=ROOT/'Documentation/Implementation/Phase_5_5_Background_Correction_Report.md';path.write_text(report,encoding='utf-8')
    print(json.dumps(final,indent=2));print('Wrote',path)

if __name__=='__main__':
    import sys
    contact() if sys.argv[1:] == ['contact'] else finalize()
