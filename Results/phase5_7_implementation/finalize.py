"""Resolution acceptance and report generated only from completed execution evidence."""
from pathlib import Path
import csv,hashlib,json,sys
from PIL import Image,ImageOps,ImageDraw
from Utilities.phase_guard import assert_phase_approved,PhaseLockError
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_7_implementation'
CMP=ROOT/'dataset/processed/preprocessing/clean_19972/resolution_comparison'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def rows(name):
    with (CMP/name).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))
def contact():
    sheet=Image.new('RGB',(1800,1100),'white');draw=ImageDraw.Draw(sheet)
    for i,p in enumerate(sorted((CMP/'visualizations').glob('*.png'))):
        with Image.open(p) as im:thumb=ImageOps.contain(im.convert('RGB'),(580,1030))
        x=i*600;sheet.paste(thumb,(x+(600-thumb.width)//2,50));draw.text((x+4,10),p.name,fill='black')
    sheet.save(OUT/'figure_contact_sheet.png')
def main():
    first=read(OUT/'real_initial.json');audit=read(OUT/'output_verification.json');reuse=read(OUT/'reuse_verification.json')
    tests=read(OUT/'stage_tests.json');synthetic=read(OUT/'synthetic_validation.json');visual=read(OUT/'visual_qa.json')
    assert tests['exit_code']==0 and tests['passed']==tests['tests_discovered']==26 and tests['failures']==tests['errors']==tests['skipped']==0
    assert all(r['status']=='PASS' for r in (audit,reuse,synthetic,visual))
    for tag in ('real_initial_cli','real_reuse_cli','independent_audit_cli'):assert read(OUT/(tag+'.json'))['exit_code']==0
    assert first['total_image_transformations']==first['total_transformation_coverage']==audit['outputs_verified']==84850
    assert audit['exact_reference_hashes']+audit['tolerance_only_outputs']==84850 and audit['maximum_absolute_error_dn']<=.0005
    assert first['synthetic_transformations']==75 and first['test_images_accessed']==first['fitted_states_count']==0
    assert all(r['train_processed_count']==13965 and r['validation_processed_count']==3005 and r['invalid_outputs_count']==0 for r in first['pipeline_results'])
    for phase in ['5']+[str(i) for i in range(6,14)]:
        try:assert_phase_approved(phase)
        except PhaseLockError:pass
        else:raise AssertionError('Unauthorized phase unlocked: '+phase)
    protected=read(OUT/'protected_before.json');changed=[n for n,s in protected.items() if sha(ROOT/n)!=s['sha256'] or (ROOT/n).stat().st_mtime_ns!=s['mtime_ns']]
    assert not changed,changed
    figures=sorted((CMP/'visualizations').glob('*.png'));assert len(figures)==3 and visual['reviewed_figure_sha256']=={p.name:sha(p) for p in figures}
    acceptance={'status':'PASS','phase':'5.7','new_independent_resolution_pipelines':5,'native_identity_alias':'P0','new_native_identity_bundles':0,
        'real_output_coverage':84850,'synthetic_outputs':75,'independent_outputs_verified':audit['outputs_verified'],
        'exact_reference_hashes':audit['exact_reference_hashes'],'tolerance_only_outputs':audit['tolerance_only_outputs'],
        'maximum_absolute_error_dn':audit['maximum_absolute_error_dn'],'absolute_tolerance_dn':.0005,'relative_tolerance':0.,
        'experimental_test_accesses':0,'modified_original_labels':0,'dataset_fits':0,'invalid_outputs':0,'augmentation':0,
        'synthetic_images_added_to_dataset':0,'model_ready_features':0,'models_initialized':0,'models_trained':0,
        'full_resized_array_collections_persisted':0,'output_channels':1,'rgb_replication':False,'cropping':False,'clipping':False,
        'original_source_images_unchanged':20000,'previous_pipeline_bundles_preserved':38,'previous_normalization_states_preserved':18,
        'protected_files_unchanged':len(protected),'immutable_resolution_bundle_files':60,'stage_tests_passed':26,'figures_reviewed':3,
        'phase6_and_later_locked':True}
    (OUT/'final_acceptance.json').write_text(json.dumps(acceptance,indent=2)+'\n',encoding='utf-8')
    comparison=rows('resolution_algorithm_comparison.csv');classes=rows('resolution_per_class_statistics.csv')
    real_table=table(['Pipeline','Train min / max DN','Train mean content intensity','Images outside 0-255','KiB per output','Seconds'],
        [[r['pipeline_id'],f"{float(r['minimum']):.6f} / {float(r['maximum']):.6f}",f"{float(r['mean_content_intensity']):.6f}",r['images_with_out_of_dn_range'],float(r['output_bytes_per_image'])/1024,f"{float(r['runtime_seconds']):.3f}"] for r in comparison])
    reference_table=table(['Pipeline','Verified outputs','Exact hashes','Tolerance-only outputs','Max absolute DN error'],
        [[r['pipeline_id'],r['production_hashes_recomputed'],r['exact_reference_hashes'],r['tolerance_only_outputs'],r['maximum_absolute_error_dn']] for r in audit['pipelines']])
    class_table=table(['Pipeline','Original class','Training images','Content mean','Content std','Outside-range images'],
        [[r['pipeline_id'],r['class_name'],r['samples'],f"{float(r['mean_content_intensity']):.6f}",f"{float(r['mean_content_std']):.6f}",r['images_with_out_of_dn_range']] for r in classes])
    report=f'''# Phase 5.7 — Resolution Transformation and Interpolation

Status: **COMPLETE_AND_VERIFIED**. Date: 2026-12-08 (Asia/Amman). Five new independent resolution alternatives produced **84,850** authorized outputs (13,965 training and 3,005 validation images per arm). S0 is an alias of the accepted P0 native baseline, with no duplicate artifact bundle or transformation count. All **26 phase tests** passed. Production, reuse and a separate all-output numerical audit exited 0.

## Exact prespecified configurations

| Alternative | Geometry H×W | Method | Native aspect treatment | Float32 bytes / output |
|---|---|---|---|---|
| S0 = P0 | 40×24 | Existing identity | Native benchmark | 3,840 |
| S1_nearest_80x48_v1 | 80×48 | Nearest neighbor | Exact 2× replication | 15,360 |
| S2_bilinear_80x48_v1 | 80×48 | Bilinear | Preserved | 15,360 |
| S3_bicubic_80x48_v1 | 80×48 | Keys cubic, a = −0.75 | Preserved | 15,360 |
| S4_bilinear_224square_v1 | 224×224 | Bilinear square warp | Horizontal scale / vertical scale = 5/3 | 200,704 |
| S5_bilinear_224pad_v1 | 224×224 canvas; 224×134 content | Bilinear, centered zero pad | Closest integer content dimensions | 200,704 |

All outputs have one grayscale channel and float32 dtype. Native uint8 values are explicitly cast to float32 before interpolation, preventing hidden uint8 rounding. There is no intensity normalization, clipping, cropping, RGB replication, learned super-resolution, augmentation, pretrained weight download or model initialization. The original images and labels are unchanged.

Nearest mapping is floor(destination_index × source_length / destination_length). Linear and cubic methods map destination pixel centers to source coordinates as (d + 0.5) × source_length / destination_length − 0.5. Out-of-bounds contributors replicate the nearest edge sample. Bilinear interpolation uses separable triangular weights. Bicubic interpolation uses the separable Keys kernel: (a+2)|t|³−(a+3)|t|²+1 for |t|≤1, a|t|³−5a|t|²+8a|t|−4a for 1<|t|<2, and zero otherwise, with a=−0.75. Negative lobes can overshoot the source range. Numerical outputs retain that overshoot; display-only grayscale limits in the figures do not modify arrays.

Production calls the installed OpenCV 4.13.0 float32 resize implementation. The independent reference uses direct NumPy float64 coordinates, separable index/weight summation and final float32 conversion; it calls no OpenCV resize or production interpolation code. Conventions are documented against the [OpenCV resize API](https://docs.opencv.org/4.13.0/da/d54/group__imgproc__transform.html) and [primary resize source](https://github.com/opencv/opencv/blob/4.13.0/modules/imgproc/src/resize.cpp). The prespecified absolute tolerance is **0.0005 DN**, with relative tolerance zero; exact output hashes are reported separately.

## Aspect ratio and padding validity

For S5, scale = 224/40 = 5.6, ideal width = 24×5.6 = 134.4, and nearest-integer half-up rounding produces 134 columns. The content rectangle is [y0=0, x0=45, y1=224, x1=179], using exclusive end coordinates. Left and right padding are exactly 45 columns; top and bottom padding are zero. Padding value is the predefined constant 0 DN, never estimated from any partition.

There are 30,016 content pixels and 20,160 padding pixels. A boolean validity mask is reconstructed from the recorded rectangle and independently hashed in every manifest row. Padding occupies 40.178571% of the canvas. Content width/height is 134/224 = 0.598214286 versus native 0.6, a −0.297619% relative aspect error. The old 136/224 proposal has +1.190476% relative error. The historical Phase 3 P5/RES-5 specification remains unchanged: its RGB, bicubic and 224×136 proposal is a research record. This explicitly versioned preprocessing implementation instead follows the current request for one-channel bilinear geometry and closest integer dimensions. Future model adapters remain unimplemented.

S4 stretches width by 224/24 = 9.333333 and height by 224/40 = 5.6. Relative horizontal stretching is therefore 1.666667. S1–S3 preserve aspect exactly. None recovers missing spatial acquisition information.

## Real training diagnostics and computational cost

{real_table}

Diagnostics use training samples only, with one deterministic representative from each of the 12 original classes. The minimum and maximum include padding for S5; means and standard deviations use valid content only. Out-of-range counts describe interpolation overshoot, not physical temperatures or new anomalies. No class-performance metric or winning method is selected.

Native raw uint8 occupies 960 bytes per array; P0 float32 occupies 3,840 bytes. A 224-square float32 image uses 196 KiB, 52.266667 times P0 memory. Holding all 16,970 such outputs would require {16970*224*224*4:,} bytes per arm, before container overhead. This implementation keeps only native source batches (16,291,200 bytes total), one transient transformed output and its bounded numerical work arrays at a time, plus manifest records and 12 training/15 synthetic representatives per arm. It persists no full resized image collection. Manifests, output hashes, operation configuration and validity metadata support later lazy transformation. The comparison payloads contain only these bounded diagnostic arrays.

Production service time: **{first['runtime_seconds']:.3f} s**. Measured CLI wall time: **{read(OUT/'real_initial_cli.json')['wall_seconds']:.3f} s**. Peak Python-traced memory: **{first['peak_memory_mb']:.3f} MiB**. This is tracemalloc high-water allocation, not process RSS or a GPU measurement; it includes prerequisite checks and metadata. Individual arm times are above. Separate audit time: **{audit['runtime_seconds']:.3f} s**, traced peak **{audit['peak_traced_mib']:.3f} MiB**. Reuse CLI time: **{read(OUT/'real_reuse_cli.json')['wall_seconds']:.3f} s**; reuse still verifies original and prior artifacts.

## Independent numerical verification

{reference_table}

Every production output was independently checked and byte-repeated before persistence. The separate audit re-decoded all 16,970 authorized native samples, recomputed all 84,850 production output hashes and independent reference hashes, and checked every persisted sample/partition/label identity, tolerance result and validity-mask hash. Its maximum observed absolute error was **{audit['maximum_absolute_error_dn']} DN**. No experimental test image was decoded.

Fifteen isolated controls cover constants 0/120/255, a two-axis gradient, a checkerboard, and bright/dark single pixels, 2×2 squares, vertical lines, horizontal lines and border patterns. They yield 75 synthetic outputs, all within the prespecified tolerance. Tests independently assert exact 2× nearest replication, analytic half-pixel bilinear weights, replicated borders, the cubic kernel values and retained overshoot, constant valid content, deterministic output bytes and exact padding placement. Synthetic controls never enter dataset manifests or fitting populations.

## Architecture, contracts and integrity

RUN.py → DALCore → the existing PreprocessingCore → ResolutionService → registered resolution operations preserves the authoritative layered architecture. ConfigurationValidator returns the typed RepresentationConfig. The accepted representation-aware repository persists the same checksum-last 12-file bundles used for candidate representations, now with explicitly declared non-native geometry and float32 intensity semantics. No old algorithm or repository was rewritten. Frozen candidate, background, denoising, contrast, normalization and raw fingerprints remain compatible.

All 38 prior independent pipeline bundles and 18 normalization states are verified before processing. All 20,000 original image files, original archive/annotations, clean dataset, canonical split and CV artifacts are checked through existing source guards. Test iteration is rejected before decoding; labels are preserved in all manifests. New operations are stateless and perform no population fitting. Invalid combinations, dtype/channel/geometry mismatches, unapproved parameters and incompatible artifacts are rejected. Missing compatible completion markers can be repaired deterministically; corrupt files are rejected before raw image decoding.

Reuse created **0** real and **0** synthetic transformations and reused all five arms. All 60 bundle files retained identical SHA-256 hashes and modification timestamps. All **{len(protected)}** protected previous artifact/report/research files also retained their hashes and timestamps. The three figures were visually reviewed at full resolution and their hashes recorded.

## Deliverables and commands

Five pipeline directories are under dataset/processed/preprocessing/clean_19972/, with preprocessing/partition manifests, operation configuration, numerical checks, source fingerprints, test-access and fit-scope validation, bounded comparison payloads and checksum completion markers. resolution_comparison/ contains algorithm/class/training/synthetic CSVs, independent verification JSON, source integrity and three diagnostic PNGs. Results/phase5_7_implementation/ retains commands, exit codes, timings, preproduction design, independent audit, protected snapshots, reuse checks, visual QA and final acceptance.

New code: Resolution_Transformation/resolution_operations.py, resolution_configuration.py, resolution_service.py, resolution_reporter.py, synthetic_validation.py; Utilities/resolution_reference.py; Visualization/resolution_plots.py; Tests/test_phase5_7_resolution.py. Central changes extend existing registry, schema, DAL/Core, VisualizationCore and CLI entry points and append new configurations. S0 does not create a new registry bundle. All earlier definitions remain unchanged.

```powershell
python -B -m unittest Tests.test_phase5_7_resolution -v
python -B RUN.py --mode preprocess-resolution --config Configuration/base_config.yaml
python -B RUN.py --mode preprocess-resolution --pipeline S5_bilinear_224pad_v1
python -B -m Results.phase5_7_implementation.execute_real_runs audit
```

The 26 tests passed without failures, errors or skips. Later phases, model code and generic project execution remain locked. Phase 5.8 can now proceed under the existing authorization; Phase 6 cannot.

## Scientific limitations

These non-radiometric JPEGs contain only 960 acquired grayscale pixels. DN values are not temperatures. Interpolation can blur tiny structures, repeat blocks, ring near edges or distort shape; padding changes the spatial support and must remain distinguishable from observed zero-valued content. Physical noise and real clean references remain unknown. Acquisition provenance includes UAV and manned aircraft, while similarity grouping does not establish farm/flight independence. Upsampling has no demonstrated predictive benefit in this project. No features, models, training, inference or predictive evaluation have been executed.

## All-class training diagnostics

{class_table}
'''
    (ROOT/'Documentation/Implementation/Phase_5_7_Resolution_Transformation_Report.md').write_text(report,encoding='utf-8')
    print(json.dumps(acceptance,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='contact':contact()
    else:main()
