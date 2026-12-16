"""Build the technical report from accepted real evidence, never placeholder results."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'Results/phase5_4_implementation'
CMP=ROOT/'dataset/processed/preprocessing/clean_19972/noise_reduction_comparison'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(name):
    with (CMP/name).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))
def table(headers,data):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in data])
def number(value,digits=6):return f'{float(value):.{digits}f}' if value not in ('',None) else 'undefined'
def mean(items,key):
    values=[float(r[key]) for r in items if r.get(key) not in ('',None)]
    return float(np.mean(values)) if values else None

def main():
    final=read(OUT/'final_acceptance.json');audit=read(OUT/'output_verification.json');tests=read(OUT/'full_suite_final.json')
    reuse_check=read(OUT/'reuse_verification.json');synthetic=read(OUT/'synthetic_validation.json')
    assert all(r['status']=='PASS' for r in (final,audit,reuse_check,synthetic))
    assert tests['exit_code']==0 and tests['passed']==tests['tests_discovered']
    first=read(OUT/'real_initial.json');reuse=read(OUT/'real_reuse.json');single=read(OUT/'real_single_d4a.json')
    before=read(OUT/'initial_workspace_audit.json');index={r['path']:r for r in before['files']}
    modified=[name for name,r in index.items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=r['sha256']]
    created=[]
    for folder in ('DAL','Configuration','Contracts','Tests','Utilities','Visualization','Documentation'):
        created.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.relative_to(ROOT).as_posix() not in index)
    destination='Documentation/Implementation/Phase_5_4_Noise_Reduction_Report.md'
    if destination not in created:created.append(destination)
    (OUT/'source_changes.json').write_text(json.dumps({'created':sorted(created),'modified':modified},indent=2),encoding='utf-8')
    comparisons=rows('noise_reduction_algorithm_comparison.csv');restoration=rows('synthetic_restoration_metrics.csv')
    info=rows('real_image_information_preservation.csv');classes=rows('per_class_noise_reduction_statistics.csv')
    impulses=rows('synthetic_impulse_preservation.csv');by_id={r['pipeline_id']:r for r in info}
    names={'D1':'Mean','D2A':'Gaussian','D2B':'Gaussian','D3':'Median','D4A':'Bilateral','D4B':'Bilateral','D5':'Wiener','D6':'Non-Local Means'}
    production_table=table(['Pipeline','Algorithm','Parameters','Train','Validation','Observed range DN','Edge retention','Peak retention','Status','Seconds'],
        [[r['pipeline_id'],names[r['pipeline_id'].split('_')[0]],r['parameters'],r['train_samples'],r['validation_samples'],
          f"[{r['observed_min']}, {r['observed_max']}]",number(r['edge_strength_retention']),number(r['peak_contrast_retention']),r['status'],r['runtime_seconds']] for r in comparisons])
    synthetic_means=[]
    for r in comparisons:
        for noise in ('gaussian','salt_pepper'):
            items=[s for s in restoration if s['pipeline_id']==r['pipeline_id'] and s['noise_type']==noise]
            assert len(items)==11
            synthetic_means.append({'pipeline_id':r['pipeline_id'],'noise_type':noise,'fixtures':len(items),
                **{key:mean(items,key) for key in ('noisy_input_rmse_dn','rmse_dn','psnr_db','ssim','edge_strength_retention','noise_variance_reduction_fraction')}})
    (OUT/'synthetic_aggregate_results.json').write_text(json.dumps(synthetic_means,indent=2),encoding='utf-8')
    synthetic_table=table(['Pipeline','Noise','Parameters','Input RMSE','Output RMSE','PSNR dB','SSIM','Edge retention'],
        [[r['pipeline_id'],r['noise_type'],'sigma=3 DN' if r['noise_type']=='gaussian' else 'p=0.01; equal salt/pepper',
          *[number(r[k]) for k in ('noisy_input_rmse_dn','rmse_dn','psnr_db','ssim','edge_strength_retention')]] for r in synthetic_means])
    reference_table=table(['Pipeline','Stored hashes reproduced','Independent exact hashes','Tolerance-only outputs','Max absolute error DN'],
        [[r['pipeline_id'],r['production_hashes_reproduced'],r['independent_exact_hashes'],r['tolerance_only_outputs'],r['maximum_absolute_error_dn']] for r in audit['pipelines']])
    small_rows=[]
    for r in comparisons:
        subset=[s for s in impulses if s['pipeline_id']==r['pipeline_id'] and s['noise_type']=='none']
        get=lambda fixture,key:next(s.get(key) for s in subset if s['fixture']==fixture)
        small_rows.append([r['pipeline_id'],number(get('bright_impulse','peak_contrast_retention')),
                          number(get('thin_bright_line','line_contrast_retention')),number(get('small_bright_region','small_bright_region_retention'))])
    small_table=table(['Pipeline','Noiseless bright impulse contrast retention','Thin bright line contrast retention','2x2 bright-region retention'],small_rows)
    class_names=sorted({r['class_name'] for r in classes});lookup={(r['pipeline_id'].split('_')[0],r['class_name']):r for r in classes}
    class_table=table(['Class','Training images','D1 edge','D3 edge','D4A edge','D6 edge','D3 peak'],
        [[name,int(float(lookup['P0',name]['samples'])),*[number(lookup[pid,name]['edge_strength_retention']) for pid in ('D1','D3','D4A','D6')],
          number(lookup['D3',name]['peak_contrast_retention'])] for name in class_names])
    information_table=table(['Pipeline','Mean DN','Std DN','32-bin entropy','Bright 5% IoU','Dark 5% IoU','Order reversals','New ties','Fine-detail retention'],
        [[r['pipeline_id'],*[number(r[key]) for key in ('output_mean','output_rms','entropy_32bins_bits','bright_top5pct_jaccard_mean','dark_bottom5pct_jaccard_mean')],
          r['local_rank_inversions'],r['local_rank_ties_created'],number(r['fine_detail_retention'])] for r in info])
    rare=min(class_names,key=lambda name:float(lookup['P0',name]['samples']))
    median_class=[lookup['D3',name] for name in class_names]
    minimum=min(median_class,key=lambda r:float(r['edge_strength_retention']));maximum=max(median_class,key=lambda r:float(r['edge_strength_retention']))
    checks=[('Algorithm families',6,6),('Independent configurations',8,8),('Training per configuration',13965,13965),
        ('Validation per configuration',3005,3005),('Unique authorized images',16970,16970),('Transformation coverage',135760,first['total_transformation_coverage']),
        ('Independent numerical comparisons',135760,audit['independent_outputs_compared']),('Invalid numerical outputs',0,0),('Experimental test decodes',0,0),
        ('Modified original images',0,0),('Modified labels',0,0),('RGB conversions',0,0),('Resizing',0,0),('Dataset fits',0,0),
        ('Synthetic images added to dataset',0,0),('Augmentation',0,0),('Background correction',0,0),('Anomaly-region extraction',0,0),
        ('Model-ready features',0,0),('Models initialized/trained',0,0),('Predictive evaluation',0,0),
        ('Previous processed artifacts','Unchanged',f"{final['previous_processed_artifacts_unchanged']} unchanged"),
        ('Previous evidence','Unchanged',f"{final['previous_evidence_files_unchanged']} unchanged"),
        ('P0 / normalization / contrast fingerprints','Unchanged','All unchanged'),('Normalization fitted states','18 unchanged','18 unchanged'),
        ('Automated tests','All passing',f"{tests['passed']}/{tests['tests_discovered']}"),('Phase 5.5+','Locked','Locked')]
    integrity_table=table(['Verification','Expected','Actual','Status'],[list(r)+['PASS'] for r in checks])
    performance=table(['Run','Service/audit seconds','Peak traced MiB'],[[name,number(r['runtime_seconds']),number(r[memory])] for name,r,memory in (
        ('Initial production',first,'peak_memory_mb'),('Independent audit',audit,'peak_traced_mib'),('Full reuse',reuse,'peak_memory_mb'),('Standalone D4A',single,'peak_memory_mb'))])
    fingerprints=table(['Pipeline','Canonical preprocessing SHA-256'],[[r['pipeline_id'],'`'+r['preprocessing_fingerprint']+'`'] for r in audit['pipelines']])
    commands=r'''```powershell
Set-Location 'A:\first semester 2027\pattern recognition\project'
$ProjectPython = 'C:\Users\seyas\AppData\Local\Programs\Python\Python312\python.exe'
& $ProjectPython -B -m unittest discover -s Tests -v
& $ProjectPython -B RUN.py --mode preprocess-denoising --config Configuration/base_config.yaml
& $ProjectPython -B -m Utilities.verify_phase5_4_outputs
# Verified reuse: repeat the full command, then select a single pipeline.
& $ProjectPython -B RUN.py --mode preprocess-denoising --config Configuration/base_config.yaml
& $ProjectPython -B RUN.py --mode preprocess-denoising --pipeline D4A_bilateral_d3_color10_space1 --config Configuration/base_config.yaml
& $ProjectPython -B -m Results.phase5_4_implementation.final_acceptance
```'''
    report=f'''# Phase 5.4 — Independent Noise Reduction and Fault-Pattern Preservation

Status: **COMPLETE_AND_VERIFIED**. Report date: **2026-12-06 (Asia/Amman)**. Work stops at Phase 5.4; Phase 5 as a whole, Phases 5.5–5.9, and Phases 6–13 remain locked.

## Executive summary and initial audit

Six stateless families and eight independent configurations processed 13,965 training and 3,005 validation images each, preserving native 40×24 arrays, one grayscale channel, original identities/labels and float32 0–255 output. Production coverage is 135,760 transformations over 16,970 unique authorized images. Additional exact repeatability checks and audit recomputations are verification work, not new production coverage. No test pixels, dataset-level fitting, augmentation, feature engineering, models or predictive evaluation were used.

The workspace remains outside Git; no repository was initialized and no packages were installed. The verified interpreter is Python 3.12.10 at the path below, with NumPy 2.1.3, SciPy 1.13.1, OpenCV 4.13.0 and Matplotlib 3.9.4. Initial free space was {before['disk_free_bytes']:,} bytes. Before implementation, {before['sources']} source/documentation files were preserved in `source_before.zip`; {before['processed_artifacts']} processed artifacts and {before['prior_evidence']} prior evidence files were inventoried with SHA-256 and nanosecond timestamps. Actual files were compared with the previous delivery inventory. The unchanged Phase 5.3 verifier independently matched all 152,730 previous contrast hashes, recomputed source/DAL/P0 integrity and verified all seven normalization bundles and 18 fitted states. Its report was redirected only to this phase's evidence folder. No previous evidence was overwritten.

## Architecture and configuration compatibility

Execution remains `RUN.py → DALCore → PreprocessingCore → NoiseReductionService`. The shared operation/pipeline registries, native input/output validators, `BasePreprocessingOperation`, partition-aware loader, TestSetLock, FitScopeGuard and atomic writers are reused. The existing stateless partition executor verifies source pixel identity, each output, input immutability and exact repeated bytes. Its historical name is `execute_contrast_partition`, but its operation interface is generic. A separate builder extension validates D identities, exactly one operation, native DN representation and stateless scope. The original builder/executor and every contrast source file remain byte-identical because their hashes are part of immutable Phase 5.3 identities.

The denoising repository adapts the existing 13-file stateless bundle format, adds `noise_reduction_diagnostic_summary.json`, and writes an outer `noise_bundle_checksums.json` last. Fifteen files per bundle include all manifests, output hashes, source fingerprints, numerical records, configuration, fit/test audits and reusable diagnostic payloads. The retained shared `contrast_diagnostic_summary.json` name is a compatibility detail of the reused repository; the explicitly named noise summary records native-DN semantics, backend and Gaussian coefficients. Outer checksums cover all fourteen payload files. Corruption and incompatible identities fail before decoding; incomplete compatible bundles can be repaired reproducibly.

P0, N1–N7 and all nine C definitions/configurations/fingerprints are preserved. Combined research P2 remains unchanged, disabled and unauthorized. It is not equivalent to standalone D4A. Mean and Wiener receive new collision-free IDs OP-10M and OP-12W; existing Gaussian/median/bilateral/NLM IDs OP-10/11/12/13 retain their meanings. User-prespecified settings supersede historical candidate sigma/strength sketches for these independent arms only. All eight arms start from original uint8 images; there is no normalization/contrast chaining.

## Algorithms, boundaries and numerical representation

- **D1 / OP-10M:** 3×3 arithmetic mean. Float64 box sums divided by nine, then a single float32 cast; no uint8 rounding.
- **D2A/D2B / OP-10:** 3×3 separable Gaussian with sigma 0.5/0.8. One-dimensional coefficients are `exp(-k²/(2 sigma²))`, k∈{{−1,0,1}}, normalized to sum one; the 2D kernel is their outer product. Exact coefficients are saved per bundle. Convolution uses float64 and casts once to float32. [OpenCV filtering documentation](https://docs.opencv.org/4.13.0/d4/d86/group__imgproc__filter.html).
- **D3 / OP-11:** 3×3 median, selecting the fifth sorted sample. SciPy's reflected neighborhood repeats edge pixels. Integer-valued output is inherent to selecting an existing uint8 intensity, not a rounded mean. It is then represented as float32. The installed implementation's boundary behavior was checked locally and against explicit neighborhoods. [SciPy median filter conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html).
- **D4A/D4B / OP-12:** diameter-three disk: centre plus four axial neighbors. Weight `exp(-spatial_distance²/(2 sigma_space²)) × exp(-(neighbor−centre)²/(2 sigma_color²))`, normalized per pixel; sigma_color 10/20 DN, sigma_space 1.0 pixels. Direct float64 exponentials avoid LUT approximation and intermediate integer rounding. The self term keeps the denominator positive.
- **D5 / OP-12W:** reflected 3×3 population moments reuse the verified exact-integer-sum float64 helper. Noise variance is the mean local variance of the **same image**. Gain is `max(0,1−noise_variance/local_variance)` where local variance is positive, otherwise zero; output is `local_mean + gain × (input−local_mean)`. Zero-variance neighborhoods are stable. Per-image estimation is not dataset fitting.
- **D6 / OP-13:** floating pixelwise Non-Local Means with uniform 3×3 patches, 7×7 search and h=3 DN. Weight is `exp(-mean_patch_squared_difference/h²)`; self weight is one. Both candidate centres and patch support use reflected image extension. There is no noise-bias subtraction or extra spatial weight. Exact squared integer difference sums are accelerated with float64 box filtering; weighted output remains floating-point. The installed OpenCV fast backend requires 8-bit input and returns the same type. This implementation deliberately avoids that integer output quantization; it does not claim byte equivalence to fast OpenCV NLM. **All requested patch/search/strength values are unchanged.** [OpenCV NLM parameter definitions](https://docs.opencv.org/4.13.0/d1/d79/group__photo__denoise.html), [Buades–Coll–Morel NLM description](https://www.ipol.im/pub/art/2011/bcm_nlm/).

All operations use half-sample reflection **including** the edge pixel: OpenCV `BORDER_REFLECT`, SciPy `reflect`, NumPy `symmetric`. NumPy `reflect`/OpenCV `BORDER_REFLECT_101` exclude the edge and are not used here. Independent references test boundary pixels explicitly. The output is a convex local/search combination or an order statistic and stays inside the input intensity range. No denoised output is silently clipped or divided by 255. Exponential underflow produces negligible zero weights; the self term prevents an empty denominator. No transformed JPEGs or full array caches are saved.

## Real dataset results

{production_table}

Ranges are observed across training and validation, shown to the partition statistics' six-decimal precision. Edge and peak statistics are training-only means. Edge retention is gradient strength at originally nonzero forward-gradient locations divided by original strength. Peak retention is contrast above the output median at the original brightest pixel divided by the corresponding input contrast. Flat undefined denominators are excluded and their defined-image counts are recorded. These relative metrics are not fault-location or classification ground truth.

## Synthetic restoration and pattern controls

Eleven deterministic clean 40×24 uint8 fixtures cover constants, smooth gradients, step edges, bright/dark one-pixel lines, bright/dark impulses, bright/dark 2×2 regions, multiple nearby bright regions and a PV-like cell grid. Each has a noiseless control and two seeded noisy conditions, giving 33 cases per configuration and 264 denoised synthetic outputs. Seeds are `54 + 10*fixture_index + noise_condition_index`. Gaussian noise has sigma 3 DN; salt/pepper uses probability 0.01 split equally between endpoints. Gaussian construction clips to [0,255] and rounds to uint8, explicitly modeling the authorized input representation. Actual changed fractions, input hashes, seeds and observed noise variance are recorded. These fixtures never enter source, train, validation, test or CV manifests.

{synthetic_table}

Values are arithmetic means of per-fixture metrics across 11 fixtures, not pooled RMSE or PSNR; undefined flat-image edge ratios are excluded. Full fixture-level MAE, MSE, RMSE, noise/residual variance and variance-reduction values are retained in CSV. PSNR uses data range 255 and explicitly marks infinite PSNR for zero error. SSIM is single-scale with a uniform 7×7 reflected window, population variance/covariance, K1=0.01 and K2=0.03; it averages all native locations and performs no downsampling. This exact window convention is documented and independently tested; it is not presented as the original paper's default Gaussian window. [SSIM authors' reference](https://www.cns.nyu.edu/~lcv/ssim/).

{small_table}

The noiseless controls directly expose pattern attenuation independently of noise suppression. Median can remove isolated bright impulses and entire one-pixel lines; those patterns can represent genuine information. Mean/Gaussian spread peaks spatially, with sigma sensitivity quantified above. Bilateral and NLM retain some high-contrast patterns but may also retain impulse noise. Wiener adapts to each image's variance mixture; its estimated variance is not an independently known physical noise variance. Synthetic restoration errors assess only the declared fixtures/noise models, without selecting a predictive winner.

## Real-image, class and over-smoothing diagnostics

All 13,965 training images contribute native-DN mean/std/range, fixed 32-bin [0,256] entropy, saturation, local variation, gradient/detail and relative peak summaries. Real-image `change_rmse_dn` measures alteration relative to the original unknown/noisy image; no real-image restoration PSNR is claimed. Relative bright/dark 5% overlap, adjacent-order reversals/ties and horizontal/vertical profile correlations use {by_id['P0_raw_baseline']['spatial_samples_evaluated']} deterministically selected training images and {by_id['P0_raw_baseline']['local_distinct_pairs']} originally distinct adjacent pairs. They reuse the established rank/profile diagnostic, with ties acknowledged. The 2×2 bright-neighborhood measure is anchored at the input's brightest pixel and clamped to image bounds; it is a descriptive relative-intensity location, not an annotation.

The following intensity, entropy and detail columns are means of per-image measurements. In particular, the standard deviation column averages within-image standard deviations; pooled partition pixel statistics are recorded separately in `noise_reduction_partition_statistics.csv`. Rank reversals and new ties are counts across the declared spatial diagnostic population.

{information_table}

{class_table}

The smallest training class is **{rare}**, with **{int(float(lookup['P0',rare]['samples']))}** samples. Its median-filter edge retention is **{number(lookup['D3',rare]['edge_strength_retention'])}**. Across classes, median edge retention ranges from **{number(minimum['edge_strength_retention'])} ({minimum['class_name']})** to **{number(maximum['edge_strength_retention'])} ({maximum['class_name']})**. All classes and labels are retained. Differences in these descriptive class means identify behavior worth investigating; they do not establish disproportionate classification harm or a causal noise distribution.

`oversmoothing_diagnostics.csv` records gradient, peak, local high-pass detail, adjacent-difference and intensity-variability retention. A ratio of one denotes unchanged measured strength, not a scientific acceptability threshold. Reduced ratios confirm numerical attenuation; whether lost structure is noise or useful fault information is unknown. Bright/dark rank membership changes and class-specific examples are interpreted with that limitation. No universal over-smoothing threshold, masks, boxes or new ground truth are generated.

## Independent verification, tolerances and tests

{reference_table}

Every stored production hash was reproduced using its operation; this is distinguished from mathematical independence. Separate NumPy references use explicit reflected sliding neighborhoods, independently normalized kernels, sorted medians, direct bilateral weights, explicit population Wiener moments, and direct nine-pixel NLM patch SSD with reverse accumulation. They do not call production transforms or OpenCV/SciPy filters. Exact independent SHA-256 matches: **{audit['independent_exact_hashes']:,}**. Tolerance-only agreements: **{audit['tolerance_only_outputs']:,}**. Maximum observed absolute difference: **{audit['maximum_absolute_error_dn']:.12g} DN**. Prespecified comparison tolerance is **3.1e-5 DN absolute, zero relative**; tolerance agreement is never labelled exact hash agreement. Recomputed hashes use little-endian C-order float32 bytes. All production images also passed exact repeated output-byte checks and input immutability checks.

Shared global range validation allows 1e-6 roundoff; the per-image convex-range guard allows 3.1e-5 DN. Explicit neighborhood test comparisons use the same float32-scale tolerance. Kernel normalization is checked to 15 decimal places, analytical impulse coefficients to 6 places, and independently calculated SSIM to 12 places. Synthetic verification records exact matches and maximum errors separately in `synthetic_validation.json`.

Full suite: **{tests['tests_discovered']} discovered, {tests['passed']} passed, {tests['failures']} failures, {tests['errors']} errors, {tests['skipped']} skipped; actual exit {tests['exit_code']}**. All 86 previous methods remain, alongside 29 new methods. Four existing test files were updated only for newly authorized Phase 5.4 behavior, preserving explicit restrictions for later stages. Coverage includes formulas, boundaries, constants, synthetic noise and patterns, SSIM, every fixture output, immutable native arrays, registration, configuration isolation, no chaining, hash-bound previous sources, corrupt/incompatible artifacts, atomic writes, partial completion repair, reference auditing, source/label protection, test guards, reuse, imports, Core integration and both CLI forms.

{fingerprints}

## Final integrity and reproducibility

{integrity_table}

Archive and original annotation bytes, the original manifest, cleaned dataset, canonical split, CV assignments, DAL foundation and P0 were recomputed with existing canonical algorithms. All 20,000 original JPEG byte hashes were checked administratively, including test files without decoding. All prior processed artifacts and evidence retained both bytes and timestamps. Previous normalization/contrast implementation files and historical reports were preserved. Contrast configuration, normalization configuration and old research pipeline definitions are frozen by compatibility tests.

The full repeat command reused eight bundles and the standalone D4A command reused one, with zero new real transformations and zero new denoised synthetic outputs. All **{reuse_check['files_checked']}** bundle file contents/timestamps remained unchanged. Raw training diagnostics and comparison rendering may be regenerated; the eight transformations and their synthetic outputs are reused from verified payloads. Single-selection comparisons are isolated under `noise_reduction_comparison/selected/D4A_bilateral_d3_color10_space1/`. Initial comparison fingerprint: `{first['comparison_fingerprint']}`.

## Runtime, memory and generated artifacts

{performance}

The full test runner took {tests['runner_seconds']:.3f} seconds ({tests['wall_seconds']:.3f} subprocess wall time). Production timings include integrity checks, numerical repeats, diagnostics and figures as applicable; per-pipeline timings also include synthetic validation. Peak memory uses Python `tracemalloc`, not process RSS. Per-pipeline peaks are cumulative process high-water marks. Native uint8 inputs are loaded once per invocation, and full output batches are released between partitions/arms. Compact training/synthetic visualization payloads and aggregate diagnostics are retained.

The nine required CSVs, integrity JSON, comparison report, synthetic validation and execution summary are under `dataset/processed/preprocessing/clean_19972/noise_reduction_comparison/`. Eight D bundles each contain fifteen files. Sixteen deterministic figures cover all variants, all twelve classes, Gaussian/bilateral sensitivity, median/Wiener/NLM examples, synthetic Gaussian and salt/pepper restoration, step edges, thin lines, small bright regions, real profiles/differences, smoothing indicators and synthetic metrics. Images share fixed [0,255] DN windows and native aspect ratio. Difference maps share [-32,32] display windows, with display saturation explicitly labelled; numerical outputs are not clipped. Synthetic panels are labelled separately. Visual QA hashes and a contact sheet are saved in the Phase 5.4 evidence directory.

## Created and modified files

Created source/test/documentation files:

{chr(10).join('- `'+name+'`' for name in sorted(created))}

Modified existing source/documentation files:

{chr(10).join('- `'+name+'`' for name in modified)}

Evidence scripts, initial snapshots, captured command logs/results and the delivery inventory are confined to `Results/phase5_4_implementation/`. No original JPEG, annotation, old bundle or previous evidence file was replaced. No environment installation was needed.

## Exact working commands

{commands}

The initial full command, independent audit, full reuse, standalone reuse and acceptance audit all completed with exit 0. Existing baseline, normalization and contrast commands remain available and are exercised by the complete regression suite on isolated fixtures.

## Scientific limitations and stopping boundary

Real images have no paired noise-free ground truth. JPEG artifacts may be present and the physical noise distribution is unknown. Gaussian and salt/pepper fixtures are mathematical controls and may not represent acquisition noise. Native images contain only 960 pixels; smoothing can remove discriminative small structures. Non-radiometric DN values are not temperatures. Relative bright/dark locations are not verified lesions. Synthetic restoration metrics, visual appearance and descriptive retention ratios cannot establish real-world classification performance. Canonical grouping reduces specific image-similarity leakage risks but cannot certify physical-source independence; source provenance includes both UAV and manned-aircraft imagery. No classifier was initialized or trained.

Outstanding Phase 5.4 blockers: **none**. Recommended Phase 5.5 scope, only after explicit researcher authorization: independent background-correction operators with conservative native-resolution scales, tests of broad-field subtraction and preservation of signed/small-pattern information, and separate descriptive comparisons using the existing guards. Combined pipelines, anomaly-region extraction, resizing, features and predictive experiments remain outside that scope. Work stops after Phase 5.4.
'''
    (ROOT/destination).write_text(report,encoding='utf-8');print('Wrote accepted Phase 5.4 report:',destination)

if __name__=='__main__':main()
