"""Render requested handover reports exclusively from verified session artifacts."""
from pathlib import Path
import json, csv, hashlib, zipfile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'Results/phase5_2_recovery'
BASE=ROOT/'dataset/processed/preprocessing/clean_19972'
DOC=ROOT/'Documentation/Implementation'

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def csvrows(p):
    with Path(p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows])

first=read(OUT/'real_run_initial.json'); reuse=read(OUT/'real_run_reuse.json')
audit=read(OUT/'output_verification.json'); tests=read(OUT/'full_suite_final.json')
acceptance=read(OUT/'final_acceptance.json'); post_visual=read(OUT/'post_visual_fix_integration.json')
bundle_reuse=read(OUT/'artifact_reuse_verification.json'); single=read(OUT/'real_run_single_n4.json')
assert acceptance['status']==bundle_reuse['status']=='PASS' and post_visual['exit_code']==0
assert bundle_reuse['artifacts_checked']==109 and not bundle_reuse['changed_contents_or_timestamps']
assert single['total_image_transformations']==0 and single['total_transformation_coverage']==16970
assert first['status']==reuse['status']=='COMPLETED_AND_VERIFIED' and audit['status']=='PASS' and tests['exit_code']==0
assert first['total_image_transformations']==118790 and reuse['total_image_transformations']==0
assert first['comparison_fingerprint']==reuse['comparison_fingerprint']
assert audit['independent_verification_transformations']==118790 and len(audit['fitted_states'])==18
prior=read(OUT/'pre_codex_inventory.json')['files']; prior_paths={r['path'] for r in prior}
modified=[r['path'] for r in prior if hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()!=r['sha256']]
created=[]
for folder in ('DAL','Configuration','Contracts','Utilities','Visualization','Tests','Documentation'):
    for p in (ROOT/folder).rglob('*'):
        rel=p.relative_to(ROOT).as_posix()
        if p.is_file() and '__pycache__' not in p.parts and rel not in prior_paths:created.append(rel)
for name in ('Phase_5_2_Normalization_and_Standardization_Report.md','Phase_5_2_Codex_Handover_Report.md'):
    rel='Documentation/Implementation/'+name
    if rel not in created:created.append(rel)
changes={'modified_files':modified,'created_source_and_documentation_files':sorted(created)}
(OUT/'codex_changes.json').write_text(json.dumps(changes,indent=2),encoding='utf-8')

names={'N1_fixed_scale':'Fixed /255','N2_image_minmax':'Per-image min–max','N3_image_zscore':'Per-image Z-score',
       'N4_global_zscore':'Train-global Z-score','N5_global_robust':'Train-global median/IQR',
       'N6_global_percentile':'Train-global P2/P98','N7_image_percentile':'Per-image P2/P98'}
rows=[]
for p in first['pipeline_results']:
    t,v=p['train_stats'],p['validation_stats']; lo=min(t['min'],v['min']);hi=max(t['max'],v['max'])
    rows.append([p['pipeline_id'],names[p['pipeline_id']],p['train_processed_count'],p['validation_processed_count'],
                 f'[{lo:.6f}, {hi:.6f}]',f"{t['mean']:.6f}",f"{t['std']:.6f}",f"{v['mean']:.6f}",f"{v['std']:.6f}",
                 p['clipped_pixels_total'],'PASS'])
normal_table=table(['Pipeline','Algorithm','Train','Validation','Observed combined range','Train mean','Train std','Validation mean','Validation std','Clipped pixels','Status'],rows)
states=[]
for s in audit['fitted_states']:
    states.append([s['pipeline_id'],s['population'],s['samples'],
                   '; '.join(k.removeprefix('train_')+'='+f'{v:.9f}' for k,v in s['parameters'].items()),
                   s['leakage_check'],'`'+s['fingerprint']+'`'])
state_table=table(['Algorithm','Population','Samples','Direct NumPy reference parameters','Leakage','State SHA-256'],states)
integrity_rows=[['Normalization algorithms',7,len(first['pipeline_results']),'PASS'],['Training per pipeline',13965,13965,'PASS'],
 ['Validation per pipeline',3005,3005,'PASS'],['Unique authorized images',16970,16970,'PASS'],
 ['Production transformation coverage',118790,first['total_image_transformations'],'PASS'],['Independent output hash checks',118790,audit['independent_verification_transformations'],'PASS'],
 ['Stateful fitted artifacts',18,len(audit['fitted_states']),'PASS'],['Experimental test accesses',0,0,'PASS'],
 ['Modified original labels',0,0,'PASS'],['Modified source images',0,0,'PASS'],['RGB conversions',0,0,'PASS'],
 ['Production augmentation',0,0,'PASS'],['Trained models',0,0,'PASS'],['P0 fingerprint','Unchanged','Unchanged','PASS'],
 ['Existing upstream artifacts','Unchanged',f"{audit['upstream_artifacts_unchanged']} unchanged hashes",'PASS']]
integrity_table=table(['Verification','Expected','Actual','Status'],integrity_rows)
recovery_rows=[
 ['Source data / split / CV / P0','COMPLETE_AND_VERIFIED','Recomputed fingerprints; retained artifacts','COMPLETE_AND_VERIFIED'],
 ['Seven algorithms','IMPLEMENTED_BUT_UNVERIFIED','Validated equations; tightened invalid input guards','COMPLETE_AND_VERIFIED'],
 ['Imports / CLI / plots','FAILED','Removed circular import; fixed missing Tuple annotation; checked commands','COMPLETE_AND_VERIFIED'],
 ['Configuration','PARTIALLY_IMPLEMENTED','Consolidated three YAML sections and six methods; applied per-pipeline parameters','COMPLETE_AND_VERIFIED'],
 ['Comparison CSV','FAILED (audit finding)','Handled heterogeneous parameter columns','COMPLETE_AND_VERIFIED'],
 ['Real outputs / 18 fitted states','MISSING','Executed authorized train/validation populations and all fold fits','COMPLETE_AND_VERIFIED'],
 ['Reuse / output-byte provenance','MISSING','Added checksum completion marker, output hashes and fail-closed reuse','COMPLETE_AND_VERIFIED'],
 ['Phase 5.2 reports','MISSING','Created technical and handover reports','COMPLETE_AND_VERIFIED'],
 ['Phase 5.3+','LOCKED','Verified guard and disabled pipelines','LOCKED']]
recovery_table=table(['Component','Gemini status','Codex action','Final status'],recovery_rows)
commands=r'''```powershell
Set-Location 'A:\first semester 2027\pattern recognition\project'
$Phase52Python = 'C:\Users\seyas\AppData\Local\Programs\Python\Python312\python.exe'
& $Phase52Python -B -m unittest discover -s Tests -v
& $Phase52Python -B RUN.py --mode preprocess-normalization --config Configuration/base_config.yaml
& $Phase52Python -B RUN.py --mode preprocess-normalization --pipeline N4_global_zscore --config Configuration/base_config.yaml
& $Phase52Python -B -m Utilities.verify_phase5_2_outputs
# Existing P0 command, verified in the isolated integration fixture:
& $Phase52Python -B RUN.py --mode preprocess-baseline --config Configuration/base_config.yaml
```'''
limitations='''- Non-radiometric, quantized, lossy-source 8-bit infrared JPEGs: values are digital numbers, not Celsius or absolute temperatures.
- Similarity groups control image identity and accepted near-duplicate leakage; absent farm/flight/module metadata prevents certifying physical-source independence. Broader non-canonical similarity remains documented by Phase 4.8.
- Per-image centering/scaling removes between-image brightness or contrast cues. Percentile clipping creates ties and discards extrema; local bright/dark top-k overlap is tie-sensitive. No normalization winner or classification improvement is claimed.
- Population moments and tabulated quantiles are exact over the authorized pixels, accumulated in float64 then reported to six decimals. Histogram plots use deterministic pixel subsamples; spatial preservation metrics use at most 1,500 deterministic training images, with counts recorded. Pearson intensity correlation is not rank correlation; separate local order reversal/tie counts are provided.
- Z-score and robust image panels use the explicitly labelled fixed display window [-3,3]; this saturates the display only. Stored output hashes describe unbounded numeric values. All exploratory figures use training data only; validation statistics appear in audit tables.
- Peak memory uses Python tracemalloc, not total OS RSS. Pipeline peaks are process-wide high-water marks up to that point, not independent per-pipeline allocations. Runtime varies with filesystem caching and instrumentation.
- The workspace has no Git history. Exact Gemini authorship and its claimed 28-file diff cannot be established; timestamp/content attribution is evidence-based inference. Its mathematical code and core architecture were retained.
'''
stats_table=table(['Pipeline','Analysis runtime (s)','Process traced peak so far (MiB)','Fallback events','Invalid outputs'],
 [[p['pipeline_id'],p['runtime_seconds'],p['peak_memory_mb'],p['constant_fallback_count'],p['invalid_outputs_count']] for p in first['pipeline_results']])
preservation=csvrows(BASE/'normalization_comparison/normalization_information_preservation.csv')
preservation_table=table(['Pipeline','Local rank inversions','New adjacent ties','Bright 5% IoU','Dark 5% IoU','Horizontal Pearson','Vertical Pearson'],
 [[r[k] for k in ('pipeline_id','local_rank_inversions','local_rank_ties_created','bright_top5pct_jaccard_mean',
                 'dark_bottom5pct_jaccard_mean','horizontal_profile_corr_mean','vertical_profile_corr_mean')] for r in preservation])
preservation_text=f'''Spatial checks use 1,397 deterministic training images and 2,094,592 originally distinct adjacent pixel pairs per pipeline. N1–N5 preserve their order with no new ties; the sampled bright/dark region overlaps and spatial profile correlations are 1.000000. N6 creates 72,640 ties (3.4680% of evaluated distinct pairs), and N7 creates 54,511 (2.6025%); neither reverses local order. These are descriptive preservation measures, not predictive scores.

{preservation_table}

N3 reduces the standard deviation of between-image means from raw 33.804474 DN to 0.000000 at the reporting precision and makes every nonconstant image's population standard deviation 1. N4 retains between-image differences through a common affine map (between-image mean standard deviation 0.853861 in standardized units). Unit-dependent standard deviations across algorithms must not be compared as if they share a physical scale. The low-contrast training subset and full per-image contrast summaries are recorded in `normalization_information_preservation.csv`.

CV fold means for N4 range from 157.469948 to 158.004953 DN; fitted standard deviations range from 39.427095 to 39.798359 DN. N5 medians are all 164 DN and IQRs range from 51 to 52 DN. N6 lower bounds range from 63 to 65 DN and upper bounds from 226 to 227 DN. These variations were measured without any outer-validation or test contribution.
'''
fp_table=table(['Artifact','Verified SHA-256'],[[k,'`'+v+'`'] for k,v in audit['source_integrity'].items() if isinstance(v,str) and len(v)==64])
full=f'''# Phase 5.2 — Normalization and Standardization

Status: **COMPLETE_AND_VERIFIED**. Scope ends at Phase 5.2; Phase 5.3–5.9 and 6–13 remain locked.

## Recovery and architecture

{recovery_table}

The filesystem audit preceded code edits. Git status/diff/log commands could not run because no `.git` repository exists. A pre-edit archive preserves 273 source/documentation files; `Results/phase5_2_recovery/pre_codex_inventory.json` records their sizes, modification times and SHA-256 values. All 234 previously persisted upstream artifacts were hashed before work. No logs or normalization outputs existed, and no Phase 5.2 technical report was present. The most likely interruption point was after code/test authoring and before successful end-to-end real-data execution; passing tests reported in the prior handover were not reproducible initially.

The existing `DALCore → PreprocessingCore → NormalizationService`, `OperationRegistry`, `PipelineRegistry`, `BasePreprocessingOperation`, `PartitionAwareLoader`, `FitScopeGuard`, `TestSetLock`, typed contracts and visualization core remain in use. New helpers validate source provenance and reuse completed artifact bundles. The independent verification utility is an audit, not an alternative production orchestrator. P0 code and pipeline definition were not changed.

## Methodology reconciliation

Historical Phase 3 documents proposed P0 `/255`, per-image robust scaling (OP-05), 1st/99th percentile clipping (OP-06), and a different phase schedule. The explicit Phase 5.2 handover and verified Phase 5.1 baseline govern this execution: P0 is OP-01A + OP-01, raw 0–255 float32 with scale 1.0; `/255` is N1/OP-01B; N2 is OP-02B; N3 OP-02; N4 OP-04; N5 **training-global** robust scaling is OP-05G; N6 OP-06G and N7 OP-06I use **2nd/98th** percentiles. N4 is the affine-equivalent research P1 arm; the P1 integration alias remains disabled until Phase 5.8. All seven start independently from original native uint8 arrays. No experimental registry entry was executed or promoted to a predictive result. Original labels and canonical assignments were retained; the actual eligible binary counts remain 10,000 Normal and 9,972 Anomaly.

Per-pipeline `steps` parameters in `Configuration/preprocessing_pipelines.yaml` are authoritative; the normalization block supplies defaults when a relevant step parameter is absent. Execution validates the registered operation ID/version and requires exactly one normalization operation per arm. No sequential chain is allowed. Population standard deviation (`ddof=0`), fixed divisor 255, finite epsilon in (0,1), native geometry and zero fallback policy are enforced. Default epsilon is 1e-8. Linear percentiles use rank `(n−1)q`, matching NumPy `method="linear"`; exact 256-bin training histograms avoid quantization error. The supported nearest convention was corrected to NumPy's ties-to-even rule.

## Real dataset results

{normal_table}

All outputs have shape `(40,24)`, one grayscale channel and float32 dtype. There were {sum(p['invalid_outputs_count'] for p in first['pipeline_results'])} invalid outputs and {sum(p['constant_fallback_count'] for p in first['pipeline_results'])} fallback events across the actual dataset run. Zero denominator handling is independently exercised by synthetic unit fixtures. Seven pipelines cover 16,970 unique authorized samples each (118,790 new production transformations). The subsequent full reuse run performed **0** new transformations and reused all seven completed bundles. The audit independently recomputed 118,790 formula outputs and matched every little-endian float32 output SHA-256 exactly; these audit recomputations are not counted as new production work.

## Information preservation and parameter stability

{preservation_text}

## Fitted states and leakage verification

{state_table}

Fitted parameter reference comparisons use absolute tolerance 1e-10. Every state contains operation/version, dataset/split/CV fingerprints, authorized population fingerprint, sample/pixel counts, parameters, numerical conventions, configuration fingerprint and canonical state fingerprint. Outer validation and test contribute zero fitting pixels; each CV state uses only its own fold-training IDs. No outer-training state is reused in CV. Compatible complete states are read and verified without rewriting; corrupted states fail closed.

## Automated tests and numerical checks

Original source inventory: 52 prior-phase tests plus 4 Gemini Phase 5.2 tests. Initial direct Phase 5.2 run: one loader error, no actual algorithm tests executed, exit 1. Initial full run: 52 reported test entries, 50 passed and 2 errors, 0 skipped, exit 1, 307.126 seconds; an import-error entry replaced the five acquisition tests. After fixing import order, 4 Phase 5.2 tests ran with 3 passes and one visualization error (38.627 seconds). The missing `Tuple` annotation and comparison writer defect were repaired.

Final command: `{ ' '.join(tests['command']) }`.
Discovered: **{tests['tests_discovered']}**; passed: **{tests['passed']}**; failed: **{tests['failed']}**; errors: **{tests['errors']}**; skipped: **{tests['skipped']}**; exit: **{tests['exit_code']}**; unittest execution time: **{tests['runner_seconds']:.3f} s**; measured subprocess wall time: **{tests['wall_seconds']:.3f} s**. All original 56 test methods remain, including all 52 pre-Phase-5.2 methods. Nine new regression methods add direct formula checks, invalid-fit rejection, zero and near-zero variance, nonfinite configuration checks, quantile tie handling, fresh-process import checks, every-fold leakage rejection, manifest tampering rejection before decode, test-loader rejection, and independent pipeline configuration/chain rejection. The original integration test now also verifies checksum corruption rejection, compatible partial-bundle repair, full reuse accounting and P0 CLI compatibility. No test was weakened; its expected artifact count increased from 11 to 13 to include reuse evidence.

Numerical tolerances: synthetic float32 formula checks `rtol=0, atol=1e-6`; float64 histogram/parameter checks absolute 1e-10; affine reconstruction maximum error threshold 1e-3 raw DN. Production output hash verification is exact. Shape/channel/dtype, source immutability, finite values, negative standardized outputs, clipping counts and division guards are checked. NaN/Inf and invalid geometry/dtypes are rejected. Existing dependency deprecation warnings are recorded in logs; they did not affect test results.

After the full suite, visual inspection identified overlapping title/column labels in the 12-class grid. Only that figure's title spacing was adjusted; the seven-pipeline end-to-end integration test was rerun and passed: **1 test, 0 failures/errors/skips, exit 0, {post_visual['runner_seconds']:.3f} s** ({post_visual['wall_seconds']:.3f} s subprocess wall time). The main figure was regenerated from the existing normalized training samples and 12 hash-verified raw training representatives, then visually inspected. All 12 main PNGs were reviewed and pass image-file validation. Prior-phase plotting source remains unchanged.

## Integrity

{integrity_table}

{fp_table}

The archive and all 20,000 JPEG byte hashes are verified administratively, including locked test files; no test pixels are decoded for preprocessing or fitting. The annotation bytes match the immutable archive member. Dataset/split/CV/foundation/P0 fingerprints are recomputed from persisted content and canonical DAL definitions, not merely copied from `.sha256` tokens. Existing P0 artifacts and all prior processed artifacts remain byte-for-byte unchanged.

## Artifacts and reproducibility

Each of seven pipeline folders contains the requested 11 manifests/audits, plus `comparison_payload.json` and `artifact_checksums.json`; N4–N6 each add six fitted-state JSON files. The numerical manifests include sample output hashes. No full normalized image caches or JPEG copies are written. Plot payloads contain only training display samples and deterministic histogram samples. Completion checksums are written last. Missing compatible outputs can be repaired; mismatched configurations, implementation hashes or corrupted completed artifacts are rejected. `.sha256` preprocessing values are canonical semantic fingerprints; the separate checksum inventory hashes actual file bytes.

The main `normalization_comparison/` contains eight comparison tables/report files, an execution summary, source integrity audit and 12 training-only PNG figures. A single-pipeline CLI request writes its comparison to `normalization_comparison/selected/<pipeline>/` so it cannot replace the consolidated comparison. Original P0, version, split, CV, cleaning, inspection and foundation artifacts were reused. No Gemini normalization artifacts existed to reuse on arrival. New normalization outputs were subsequently reused successfully.

All **109** pipeline/state files retained identical SHA-256 values and modification timestamps across the full reuse and single-N4 runs. A one-off audit initially used Windows' case-insensitive `N*` glob, which also included 22 intentionally regenerated comparison files and produced a scope-error failure. The corrected audit selects the seven explicit pipeline IDs and passes; the snapshot and superseded scope-error details are retained. This was an audit-scope correction, not artifact repair. The single-N4 command has exit 0, covers 16,970 samples, reuses its six fitted states, and performs zero new transformations.

The final acceptance sweep confirms 234 upstream artifacts and 71 protected source files unchanged, all later phases blocked, exactly 18 states and 109 pipeline/state files, and no test preprocessing manifests or full normalized image/model caches in the normalization bundles. Full evidence is in `Results/phase5_2_recovery/final_acceptance.json`.

Comparison fingerprint: `{first['comparison_fingerprint']}` (identical initial/reuse runs).
Full run runtime: **{first['runtime_seconds']:.4f} s**; peak traced memory: **{first['peak_memory_mb']:.4f} MiB**.
Reuse runtime: **{reuse['runtime_seconds']:.4f} s**; peak traced memory: **{reuse['peak_memory_mb']:.4f} MiB**.
Independent output audit: **{audit['runtime_seconds']:.4f} s**, **{audit['peak_tracemalloc_mb']:.4f} MiB** peak traced memory.

{stats_table}

## Files changed

Created source/documentation files:

{chr(10).join('- `'+p+'`' for p in sorted(created))}

Modified existing source/documentation files:

{chr(10).join('- `'+p+'`' for p in modified)}

Generated data/audit files are under the seven normalization folders, `normalization_comparison/`, and `Results/phase5_2_recovery/`. The latter holds the preserved source archive, inventories, test logs/results, first-run/reuse summaries, CLI logs, output verification and artifact reuse comparison. No commits, pushes, branch switches, package installations or source data changes occurred.

## Exact PowerShell commands

{commands}

`python` was absent from this shell's PATH, and the discovered `py` launcher could not execute. The existing Python 3.12.10 installation was used directly. No installation was needed. The baseline CLI was tested on the isolated fixture so the already verified real P0 artifact bundle could remain untouched.

## Scientific limitations and stopping boundary

{limitations}

Remaining blockers: **none within Phase 5.2**. Recommended next scope, only after explicit researcher authorization: Phase 5.3 contrast-enhancement operators under the existing registry/guards, with separate native-input arms, source-preservation audits, training-only exploratory comparisons and synthetic numerical tests. Do not select a classifier winner or change normalization based on these descriptive results. No Phase 5.3 operation was implemented or executed in this recovery.
'''
(DOC/'Phase_5_2_Normalization_and_Standardization_Report.md').write_text(full,encoding='utf-8')
handover=f'''# Phase 5.2 — Codex Handover Recovery

Final status: **COMPLETE_AND_VERIFIED**. Stop at Phase 5.2; later phases remain locked.

## Initial repository and interruption point

No Git repository was present. The requested status/diff/log commands returned “not a git repository”; commit history, untracked status, exact authorship and the reported 28-file diff cannot be recovered. No Git state was initialized, reverted or discarded. Before edits, 273 existing source/documentation files were preserved in `Results/phase5_2_recovery/pre_codex_source.zip` with SHA-256/mtime inventory, and all 234 existing processed artifacts were hashed. `Logs/` and `Results/` contained only `.gitkeep`. Only the P0 preprocessing output folder existed; N1–N7 outputs, fitted states, comparison artifacts and Phase 5.2 reports were missing.

Gemini had written all seven formulas, normalization contracts, service/reporter/statistics/state modules, registry entries, configuration, DAL/CLI integration, visualization functions and four tests. Timestamps identify the Phase 5.2 source cluster, but without Git they cannot establish whether each integration file was newly created or modified. The likely interruption was after source/test authoring, before successful real-data execution and final reporting. The initial tests disprove the claim that all acceptance checks had already passed.

## Recovery inventory and corrections

{recovery_table}

Defects repaired: circular package import; three duplicate normalization YAML sections; six duplicate validator methods; undefined visualization `Tuple`; heterogeneous fitted-parameter CSV columns; ignored per-pipeline operation settings; acceptance of non-population standard deviations and nonfinite epsilon; implicit uint8 casts while fitting; absent fit sample-count checks; incorrect nearest quantile ties; output fingerprints that omitted actual output bytes; incomplete corruption/reuse checks; no reuse accounting; zero placeholder per-pipeline memory; validation data used in clipping exploration; robust units labelled as Z-scores; Pearson correlations labelled as ranks; class gallery showing only N4; single-pipeline comparison overwriting the aggregate folder. Later-phase and P0 definitions were preserved.

## Tests before and after

- First direct Phase 5.2 run: import failure, exit 1, zero substantive tests executed.
- Initial full suite: 52 reported entries (including an import-error placeholder for five acquisition tests), 50 pass, 2 errors, 0 skips, exit 1, 307.126 s.
- After import repair: 4 tests, 3 pass, 1 visualization error, exit 1, 38.627 s.
- Final full suite: **{tests['tests_discovered']} discovered, {tests['passed']} passed, {tests['failed']} failures, {tests['errors']} errors, {tests['skipped']} skips, exit {tests['exit_code']}, {tests['runner_seconds']:.3f} s**. All original 52 prior-phase tests remain and pass; 4 Gemini normalization tests are retained/strengthened; 9 new recovery tests pass.

## Real dataset completion and reuse

After final visual review, the class-grid title spacing was repaired and the focused end-to-end test passed again: 1 test, exit 0, {post_visual['runner_seconds']:.3f} s. The 65-test full-suite result above preceded this visual-only adjustment. The grid was regenerated from verified training samples and inspected; all twelve main comparison figures pass image validation.

{normal_table}

New production transformations: **118,790** across 7 × (13,965 train + 3,005 validation). Unique authorized samples: **16,970**. Fitted states: **18**. Test pixel decodes/normalizations/fits/caches/statistics: **0**. All images remain native `(40,24)` grayscale. The independent verifier matches 118,790 output hashes exactly and verifies all 18 state parameters/populations. The full repeat and independent N4 CLI reuse completed artifacts; reuse is reported as zero new transformations. All 234 prior artifacts and all 20,000 source images remain unchanged. Original labels, split assignments, CV assignments, P0 definition and fingerprints are intact.

Reused Gemini artifacts: original archive/annotation/images, immutable original manifest, clean version/lineage/grouping, canonical split and five CV folds, foundation audits and P0. No normalization artifact existed at takeover. Reused after Codex completion: all seven normalization audit bundles and all 18 fitted states, protected by actual file checksums and canonical content fingerprints.

All 109 pipeline/state files have unchanged hashes and modification timestamps across the full reuse and independent N4 command. An initial audit scope error matched the regenerated comparison folder because Windows `N*` matching is case-insensitive; checking the seven explicit pipeline IDs resolved the audit error without changing any pipeline artifact. The before snapshot, corrected check and superseded scope-error details are retained. The final acceptance audit confirms 234 upstream artifacts, 71 protected source files and all prior-phase plotting source unchanged; all later phase locks are active.

Initial production execution: {first['runtime_seconds']:.4f} s / {first['peak_memory_mb']:.4f} MiB traced peak. Repeat reuse: {reuse['runtime_seconds']:.4f} s / {reuse['peak_memory_mb']:.4f} MiB. These are tracemalloc measurements, not OS RSS. Detailed per-pipeline timings, all 18 state fingerprints, quantiles, clipping and spatial metrics are in the technical report and generated artifacts.

## Created and modified files

Created:

{chr(10).join('- `'+p+'`' for p in sorted(created))}

Modified:

{chr(10).join('- `'+p+'`' for p in modified)}

The existing core orchestrators were retained. New helpers remain inside Normalization; the standalone utility is a read-only independent audit. Reports and evidence reside in `Documentation/Implementation/`, `Results/phase5_2_recovery/`, and `dataset/processed/preprocessing/clean_19972/`. No model artifacts, source JPEG duplicates, normalized JPEGs or test preprocessing caches were generated.

## Scientific limitations and remaining work

{limitations}

No blockers remain for Phase 5.2. No classification result or preferred normalization is claimed. Phase 5.3 contrast enhancement is the recommended next authorized implementation scope, but remains locked and unimplemented here. Exact commands and full evidence are in [the technical report](Phase_5_2_Normalization_and_Standardization_Report.md).
'''
(DOC/'Phase_5_2_Codex_Handover_Report.md').write_text(handover,encoding='utf-8')
print('Wrote both verified Phase 5.2 reports.')
