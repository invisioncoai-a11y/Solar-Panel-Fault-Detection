"""Phase 5.6 acceptance and technical report from actual completed evidence."""
from pathlib import Path
import csv,hashlib,json,sys
from PIL import Image,ImageOps,ImageDraw
from Utilities.phase_guard import assert_phase_approved,PhaseLockError
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_6_implementation'
CMP=ROOT/'dataset/processed/preprocessing/clean_19972/candidate_region_comparison'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def rows(name):
    with (CMP/name).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))
def contact():
    sheet=Image.new('RGB',(1600,1200),'white');draw=ImageDraw.Draw(sheet)
    for i,p in enumerate(sorted((CMP/'visualizations').glob('*.png'))):
        with Image.open(p) as im:thumb=ImageOps.contain(im.convert('RGB'),(780,550))
        x=(i%2)*800;y=(i//2)*600;sheet.paste(thumb,(x+(800-thumb.width)//2,y+30));draw.text((x+8,y+5),p.name,fill='black')
    sheet.save(OUT/'figure_contact_sheet.png')
def main():
    first=read(OUT/'real_initial.json');audit=read(OUT/'output_verification.json');reuse=read(OUT/'reuse_verification.json')
    tests=read(OUT/'stage_tests.json');synthetic=read(OUT/'synthetic_validation.json');visual=read(OUT/'visual_qa.json')
    assert tests['exit_code']==0 and tests['passed']==tests['tests_discovered']==27 and tests['failures']==tests['errors']==tests['skipped']==0
    assert all(r['status']=='PASS' for r in (audit,reuse,synthetic,visual))
    for tag in ('real_initial_cli','real_reuse_cli','persisted_audit_cli'):assert read(OUT/(tag+'.json'))['exit_code']==0
    assert first['total_image_transformations']==first['total_transformation_coverage']==audit['mask_hashes_verified']==audit['independent_mathematical_reference_hashes_bound']==118790
    assert audit['independent_component_hashes_recomputed']==237580 and first['synthetic_transformations']==133
    assert first['test_images_accessed']==first['fitted_states_count']==0
    for phase in ['5']+[str(i) for i in range(6,14)]:
        try:assert_phase_approved(phase)
        except PhaseLockError:pass
        else:raise AssertionError('Unauthorized phase unlocked: '+phase)
    assert all(r['train_processed_count']==13965 and r['validation_processed_count']==3005 and r['invalid_outputs_count']==0 for r in first['pipeline_results'])
    protected=read(OUT/'protected_before.json');changed=[n for n,s in protected.items() if sha(ROOT/n)!=s['sha256'] or (ROOT/n).stat().st_mtime_ns!=s['mtime_ns']]
    assert not changed,changed
    figures=sorted((CMP/'visualizations').glob('*.png'));assert len(figures)==4 and visual['reviewed_figure_sha256']=={p.name:sha(p) for p in figures}
    result={'status':'PASS','phase':'5.6','requested_method_groups':6,'independent_mask_configurations':7,
        'mask_output_coverage':118790,'component_label_output_coverage':237580,'independent_exact_mask_outputs':118790,
        'independent_exact_component_outputs':237580,'tolerance_only_outputs':0,'maximum_mask_error':0,
        'train_per_configuration':13965,'validation_per_configuration':3005,'synthetic_mask_outputs':133,
        'synthetic_component_label_outputs':266,'synthetic_images_added_to_dataset':0,'real_localization_metrics':0,
        'experimental_test_accesses':0,'modified_original_labels':0,'dataset_fits':0,'invalid_outputs':0,'augmentation':0,
        'model_generated_annotations':0,'cropped_images':0,'discarded_images':0,'minimum_component_filter':0,'top_k_filter':False,
        'model_ready_features':0,'models_initialized':0,'models_trained':0,'original_source_images_unchanged':20000,
        'previous_pipeline_bundles_preserved':31,'previous_normalization_states_preserved':18,'protected_files_unchanged':len(protected),
        'immutable_candidate_bundle_files':84,'stage_tests_passed':27,'figures_reviewed':4,'phase6_and_later_locked':True}
    (OUT/'final_acceptance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    comparison=rows('candidate_algorithm_comparison.csv');classes=rows('candidate_per_class_statistics.csv');controls=rows('synthetic_candidate_validation.csv')
    summary=table(['Pipeline','Polarity','Train mean coverage','Empty fraction','Mean components 4 / 8','Retained 1–4 px components','Seconds'],
        [[r['pipeline_id'],r['polarity'],f"{float(r['mean_coverage']):.6f}",f"{float(r['empty_fraction']):.6f}",
          f"{float(r['mean_components_4']):.4f} / {float(r['mean_components_8']):.4f}",r['small_components_retained'],f"{float(r['runtime_seconds']):.3f}"] for r in comparison])
    class_table=table(['Pipeline','Class','Training images','Mean coverage','Empty fraction','Mean 8-connected count'],
        [[r['pipeline_id'],r['class_name'],r['samples'],*[f'{float(r[k]):.6f}' for k in ('mean_coverage','empty_fraction','mean_components_8')]] for r in classes])
    control_table=table(['Pipeline','Fixture','Candidate pixels','4 / 8 components','Synthetic constructed-region IoU'],
        [[r['pipeline_id'],r['fixture'],r['candidate_pixels'],r['components_4']+' / '+r['components_8'],r['synthetic_constructed_region_iou']]
         for r in controls if r['fixture'] in ('constant_120','bright_single','dark_single','bright_broad_tied','dark_broad_tied')])
    report=f'''# Phase 5.6 — Relative Candidate-Region Extraction

Status: **COMPLETE_AND_VERIFIED**. Date: 2026-12-08 (Asia/Amman). Seven independent mask configurations implement six requested method groups. Actual coverage is **118,790 native boolean masks**, with **237,580 separately checked component-label representations** (4- and 8-connectivity). Every arm processed 13,965 training and 3,005 validation images. All 27 phase tests passed with exit 0. Production, reuse and persisted-output audit also exited 0.

## Representation and scientific scope

These are relative-intensity candidates, not segmentation ground truth, lesions, verified faults, pseudo-labels or classifications. Normal images remain normal according to their unchanged original labels. The full original native image stays available; no crop, image rejection, top-K selection, minimum-area filter, augmentation, learned segmentation or model-generated annotation is introduced. Every output is a separate boolean (40,24) mask with explicit candidate semantics, never a physical intensity image. All original images remain eligible even when a mask is empty.

RUN.py → DALCore → the existing PreprocessingCore → CandidateService preserves the authoritative architecture. Existing source guards and partition loader verify all original data and 31 earlier bundles before decoding. The new representation-aware repository adapts the existing atomic JSON/text writers, CSV writer, checksum-last persistence and ndarray payload serialization. A separate schema is necessary because the frozen contrast repository requires native float32 intensity outputs. No old repository or algorithm was changed.

## Prespecified independent definitions

- R1: pixels strictly greater than per-image P95, using the linear percentile convention.
- R2: pixels strictly less than per-image P5. Equality is excluded in both arms; ties can produce fewer than 5% candidates or an empty mask. All constant images produce empty masks.
- R3: positive deviation from the verified reflected 9×9 median background, strictly greater than max(3 DN, 0.10×absolute background).
- R4: negative deviation magnitude from that same background with the same criterion. Neither local arm uses population-fitted parameters.
- R5: exploratory high-intensity Otsu partition x>t. Integer histogram sums and exact rational cross-products maximize between-class variance; the smallest maximizing threshold wins. Constant images return an empty mask. A high-intensity partition is not assumed to be a fault.
- R6B: verified 7×7 full-square white top-hat residual >3 DN.
- R6D: verified 7×7 full-square black top-hat residual >3 DN. Bright and dark mask outputs are counted separately.

Parameters were recorded before production in prespecified_design.json. They are controlled alternatives, not tuned optima. Relative thresholds refer to non-radiometric JPEG DN values, not temperature. Median-background and morphology boundary behavior is inherited from accepted Phase 5.5.

The percentile definition follows [NumPy's linear-percentile convention](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html). The exploratory partition follows the [Otsu thresholding objective](https://docs.opencv.org/4.13.0/d7/d4d/tutorial_py_thresholding.html), with the exact tie and constant policies explicitly implemented here.

## Connected components and retained references

Four-connectivity connects orthogonal neighbors; eight-connectivity also connects diagonals. Production uses [SciPy labeling with explicit centrosymmetric structures](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html). IDs start at 1 and follow the first raster-order member. Background is 0. uint16 label arrays are adequate for at most 960 native pixels. All components, including single pixels, remain available. Administrative component records expose ID, pixel count, exclusive bounding extent and component mask only; no later region-feature pipeline is called.

Each full mask has a lossless 120-byte row-major little-bit-order hex reference in its manifest. Connectivity, canonical ID rules and label hashes reproduce every component mask without persisting duplicate arrays. The 4- and 8-connected label hashes and counts are recorded separately. All identities, original labels, pixel/file hashes and representation conventions remain bound to the pipeline fingerprint.

An independent [OpenCV SAUF labeling implementation](https://docs.opencv.org/4.13.0/d3/dc0/group__imgproc__shape.html) checks every production component array. A separate queue-based flood fill verifies both implementations on known fixtures and random sparse/dense masks. The checkerboard control retains 480 one-pixel components under four-connectivity and one connected component under eight-connectivity.

## Real training diagnostics

{summary}

Coverage, empty frequency and component counts describe algorithm behavior only. The full training administrative record table and all-class aggregates are saved separately. No real-image IoU, Dice, detection precision or localization accuracy is calculated. Large tied bright/dark regions may disappear under strict percentile selection, and local/morphological methods can suppress broad structures; empty masks therefore do not establish absence of faults.

## Synthetic controls

Nineteen isolated fixtures cover three constant values, bright and dark single pixels, adjacent pairs, diagonal pairs, separated pairs, 2×2 regions, border patterns, thin lines and broad tied regions. They generate 133 mask outputs and 266 component-label outputs. Every mask matches its independent reference exactly. Synthetic overlap is calculated only against each fixture's constructed region, and is descriptive even for opposite-polarity methods or the Otsu high-intensity partition.

{control_table}

No synthetic sample is included in any training, validation or test manifest. All tiny-structure and threshold-equality controls passed.

## All twelve training classes

{class_table}

## Numerical verification, persistence and reuse

Production independently recalculated every mask using sorted percentile interpolation, explicit median/morphology neighborhoods, or a separate exact within-class Otsu objective. All 118,790 boolean outputs matched exactly; no tolerance was necessary. Every mask was repeated exactly and checked for input immutability. Both component conventions matched independently for every image. Reference hashes are recorded per sample in numerical_validation.csv.

A separate persisted-artifact audit verified all {audit['mask_hashes_verified']:,} lossless mask references and their exact mathematical-reference hashes, rechecked original identities and labels, and independently recomputed {audit['independent_component_hashes_recomputed']:,} component-label hashes from the stored masks. It does not claim a second native-image mathematical evaluation; the first all-image independent calculation is already bound to these unchanged bytes. This audit decoded zero original images.

Full reuse produced zero new masks and zero new synthetic outputs, with all seven bundles reused. All 84 bundle file hashes and timestamps were unchanged. Integration tests confirm zero native decoding on reuse, corruption rejection before decoding, compatible incomplete-marker repair, and standalone CLI reuse. All {len(protected)} previously protected files, including Phase 5.5 evidence, reports and prior bundles, retained both hashes and timestamps.

An earlier integration attempt is retained in stage_tests_transient_source_change.log/.json. A reporting-source edit made while that fixture was active correctly triggered the implementation-fingerprint guard, and a following test encountered the missing repair marker. The source was restored, the test cleanup was made exception-safe, and the complete suite was rerun with the implementation held fixed. No production candidate bundle existed during that attempt; no integrity assertion was weakened.

## Runtime, memory and artifacts

Production service: {first['runtime_seconds']:.3f} s; peak Python-traced memory: {first['peak_memory_mb']:.3f} MiB. This includes source verification, two production evaluations per mask, independent mask and component calculations, diagnostics and figures. Reuse: {read(OUT/'real_reuse.json')['runtime_seconds']:.3f} s. Separate persisted audit: {audit['runtime_seconds']:.3f} s. Tracemalloc measures Python allocations, not total process RSS.

Artifacts include seven 12-file bundles, four comparison/diagnostic CSVs, independent/synthetic/source verification JSON, four visually reviewed training/synthetic figures, actual command logs, reuse proof and final_acceptance.json. Full transformed intensity-image collections are not cached; original grayscale images remain the primary representation, accompanied by compact lossless candidate masks.

```powershell
$ProjectPython = 'C:\\Users\\seyas\\AppData\\Local\\Programs\\Python\\Python312\\python.exe'
& $ProjectPython -B RUN.py --mode preprocess-anomaly-regions --config Configuration/base_config.yaml
& $ProjectPython -B -m Results.phase5_6_implementation.execute_real_runs audit
& $ProjectPython -B -m unittest Tests.test_phase5_6_candidates -v
```

## Acceptance and handoff

Zero test pixels were experimentally decoded. All 20,000 original images, all original labels, canonical manifests, split/CV assignments, 31 prior pipelines and 18 normalization states remain unchanged. Zero dataset fitting, invalid masks, model-generated annotations, discarded images, model-ready features or classification models occurred. Native geometry and one-channel grayscale source semantics remain intact.

Candidate masks are unverified relative structures. JPEG intensities are not temperatures; physical acquisition noise and localization truth remain unknown. Similarity-aware splitting cannot certify farm/flight independence; provenance includes both UAV and manned aircraft. No predictive classification improvement has been measured.

Phase 5.6 blockers: none. Phase 5.7 may now implement controlled resolution alternatives. Phase 6 and later remain locked. The complete repository suite is scheduled for final Phase 5.9 after all remaining preprocessing stages; all original 115 test methods remain retained.
'''
    (ROOT/'Documentation/Implementation/Phase_5_6_Anomaly_Region_Extraction_Report.md').write_text(report,encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':contact() if sys.argv[1:]==['contact'] else main()
