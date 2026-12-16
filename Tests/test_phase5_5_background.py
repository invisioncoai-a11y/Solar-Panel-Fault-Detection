"""Independent mathematical, boundary, signed-output and real Core fixture checks."""
from pathlib import Path
import copy,json,subprocess,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import yaml
import RUN
from Configuration.schema_validator import ConfigurationValidator,ConfigurationError
from DAL.dal_core import DALCore
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import OperationRegistry,PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.background_pipeline_builder import build_background_pipeline
from DAL.Data_Preprocessing.Background_Correction.background_artifact_repository import verify_dependencies,bundle_identity,load_background_bundle
from DAL.Data_Preprocessing.Background_Correction.synthetic_validation import fixtures,run_synthetic
from DAL.Data_Preprocessing.Background_Correction.background_metrics import image_metrics
from Utilities.background_reference import reference_background,REFERENCE_ATOL
from Utilities.hashing import compute_file_sha256
from Utilities.phase_guard import assert_phase_approved,PhaseLockError
from Tests.test_phase5_2_normalization import _create_temp_phase52_workspace

ROOT=Path(__file__).resolve().parents[1]

class TestBackgroundMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=ConfigurationValidator(ROOT).load_background_config()
        cls.ops={pid:build_background_pipeline(cls.config,pid)[0] for pid in cls.config.active_pipelines}
    def test_six_arms_five_families_and_native_metadata(self):
        self.assertEqual(len(self.ops),6);self.assertEqual(len({op.operation_id for op in self.ops.values()}),5)
        for op in self.ops.values():
            self.assertFalse(op.requires_fitting);self.assertEqual(op.fit_scope,'stateless');self.assertEqual(op.authorized_phase,'5.5')
            self.assertEqual(op.output_representation['shape'],[40,24]);self.assertEqual(op.output_representation['dtype'],'float32')
    def test_constant_images(self):
        for value in (0,1,127,255):
            x=np.full((40,24),value,dtype=np.uint8)
            for op in self.ops.values():np.testing.assert_allclose(op.transform(x),0,atol=REFERENCE_ATOL,rtol=0)
    def test_gaussian_normalized_coefficients(self):
        for pid in list(self.ops)[:2]:
            op=self.ops[pid];self.assertAlmostEqual(float(op.kernel.sum()),1.,places=15)
            np.testing.assert_array_equal(op.kernel,op.kernel[::-1]);self.assertEqual(len(op.kernel),op.params['kernel_size'])
    def test_gaussian_impulse_formula(self):
        x=np.zeros((40,24),np.uint8);x[20,12]=180
        for pid in list(self.ops)[:2]:
            op=self.ops[pid];y=op.transform(x);k=op.kernel;mid=len(k)//2
            self.assertEqual(y[20,12],np.float32(180*(1-k[mid]**2)))
            self.assertEqual(y[20,13],np.float32(-180*k[mid]*k[mid+1]))
    def test_explicit_reflection_at_all_borders(self):
        x=np.zeros((40,24),np.uint8);x[0,0]=255;x[-1,-1]=180;x[:,0]+=0
        for op in self.ops.values():np.testing.assert_allclose(op.transform(x),reference_background(x,op.operation_name,op.params)[1],atol=REFERENCE_ATOL,rtol=0)
    def test_median_exact_order_statistic(self):
        op=self.ops['B2_median_k9_v1'];x=np.arange(960).reshape(40,24).astype(np.uint8)
        self.assertEqual(op.estimate_background(x)[20,12],np.sort(x[16:25,8:17].ravel())[40])
    def test_morphological_anti_extensive_and_extensive(self):
        x=np.random.default_rng(55).integers(0,256,(40,24),dtype=np.uint8)
        opening=self.ops['B3_white_tophat_square7_v1'].estimate_background(x)
        closing=self.ops['B4_black_tophat_square7_v1'].estimate_background(x)
        self.assertTrue(np.all(opening<=x));self.assertTrue(np.all(closing>=x))
        np.testing.assert_array_equal(self.ops['B3_white_tophat_square7_v1'].estimate_background(opening.astype(np.uint8)),opening)
        np.testing.assert_array_equal(self.ops['B4_black_tophat_square7_v1'].estimate_background(closing.astype(np.uint8)),closing)
    def test_tophat_polarity_and_duality(self):
        x=np.full((40,24),120,np.uint8);x[20,12]=200;x[6,5]=40
        white=self.ops['B3_white_tophat_square7_v1'];black=self.ops['B4_black_tophat_square7_v1']
        self.assertEqual(white.transform(x)[20,12],80);self.assertEqual(white.transform(x)[6,5],0)
        self.assertEqual(black.transform(x)[6,5],80);self.assertEqual(black.transform(x)[20,12],0)
        np.testing.assert_array_equal(white.transform(255-x),black.transform(x))
    def test_plane_removes_exact_affine_surface(self):
        yy,xx=np.indices((40,24));x=(50+2*xx+3*yy).astype(np.uint8)
        op=self.ops['B5_plane_first_order_v1'];np.testing.assert_allclose(op.transform(x),0,atol=REFERENCE_ATOL,rtol=0)
        self.assertLess(np.linalg.cond(op.design),2)
    def test_plane_residual_orthogonality(self):
        x=np.random.default_rng(8).integers(0,256,(40,24),dtype=np.uint8);op=self.ops['B5_plane_first_order_v1']
        r=x.astype(float)-op.estimate_background(x)
        np.testing.assert_allclose(op.design.T@r.ravel(),0,atol=1e-8,rtol=0)
    def test_signed_values_not_clipped_or_normalized(self):
        x=np.full((40,24),120,np.uint8);x[10,10]=240;x[25,15]=0
        for pid,op in self.ops.items():
            y=op.transform(x)
            if pid.startswith(('B1','B2','B5')):self.assertLess(y.min(),-1);self.assertGreater(y.max(),1)
    def test_independent_reference_random_and_constructed(self):
        rng=np.random.default_rng(551)
        for x in [rng.integers(0,256,(40,24),dtype=np.uint8) for _ in range(4)]+[f['input'] for f in fixtures().values()]:
            for op in self.ops.values():np.testing.assert_allclose(op.transform(x),reference_background(x,op.operation_name,op.params)[1],atol=REFERENCE_ATOL,rtol=0)
    def test_input_immutable_and_exact_repeatability(self):
        x=np.random.default_rng(2).integers(0,256,(40,24),dtype=np.uint8);x.setflags(write=False);before=x.tobytes()
        for op in self.ops.values():self.assertEqual(op.transform(x).tobytes(),op.transform(x).tobytes());self.assertEqual(x.tobytes(),before)
    def test_reconstruction_for_every_fixture(self):
        for item in fixtures().values():
            for op in self.ops.values():np.testing.assert_allclose(op.estimate_background(item['input'])+op.reconstruction_sign*op.transform(item['input']),item['input'],atol=REFERENCE_ATOL,rtol=0)
    def test_synthetic_protocol_counts_and_large_pattern_loss(self):
        self.assertEqual(len(fixtures()),13)
        for pid,op in self.ops.items():
            result=run_synthetic(pid,op);self.assertEqual(result['verification']['synthetic_outputs'],13)
            self.assertEqual(result['verification']['dataset_images_added'],0)
        white=self.ops['B3_white_tophat_square7_v1']
        self.assertEqual(float(white.transform(fixtures()['large_bright']['input']).max()),0.)
        self.assertEqual(float(white.transform(fixtures()['small_bright']['input']).max()),60.)
    def test_reject_wrong_inputs_and_invalid_parameters(self):
        x=np.zeros((40,24),np.uint8)
        for op in self.ops.values():
            for invalid in (x.astype(np.float32),x[:24],x[...,None]):
                with self.assertRaises(ValueError):op.transform(invalid)
            with self.assertRaises(ValueError):type(op)({'unknown':True})
            with self.assertRaises(ValueError):type(op)({'boundary':'reflect101'})
        with self.assertRaises(ValueError):OperationRegistry().instantiate('gaussian_background_subtract',{'kernel_size':15,'sigma':2.})
    def test_descriptive_metrics_keep_signed_polarity(self):
        x=fixtures()['small_dark']['input'];op=self.ops['B4_black_tophat_square7_v1']
        metrics=image_metrics(x,op.transform(x),op.reconstruction_sign)
        self.assertGreater(metrics['dark_contrast_retention'],.99);self.assertEqual(metrics['negative_fraction'],0)
    def test_all_previous_definitions_and_hash_bound_sources_frozen(self):
        frozen=json.loads((ROOT/'Tests/fixtures/phase54_configuration_reference.json').read_text(encoding='utf-8'))
        current=yaml.safe_load((ROOT/'Configuration/preprocessing_pipelines.yaml').read_text(encoding='utf-8'))['pipelines']
        for key,value in frozen['pipelines'].items():self.assertEqual(current[key],value)
        base=ConfigurationValidator(ROOT).load_base_config()
        for key,value in frozen['base_config_sections'].items():self.assertEqual(base[key],value)
        for path,sha in frozen['hash_bound_sources'].items():self.assertEqual(compute_file_sha256(ROOT/path),sha)
    def test_requested_phase_authorization_and_later_locks(self):
        for i in range(1,10):assert_phase_approved('5.'+str(i))
        for phase in ['5']+[str(i) for i in range(6,14)]:
            with self.assertRaises(PhaseLockError):assert_phase_approved(phase)
        self.assertEqual(RUN.main(['--mode','extract-features']),2)
    def test_import_order(self):
        for code in ('from DAL.Data_Preprocessing.Background_Correction.background_service import BackgroundService; import RUN',
                     'from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import OperationRegistry; from DAL.dal_core import DALCore'):
            p=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True);self.assertEqual(p.returncode,0,p.stderr)

class TestBackgroundIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root,cls.path,cls.raw=_create_temp_phase52_workspace(Path(cls.tmp.name))
        base=ConfigurationValidator(ROOT).load_base_config();cls.raw['normalization']['generate_visualizations']=False
        for section in ('contrast_enhancement','noise_reduction','background_correction'):
            cls.raw[section]=copy.deepcopy(base[section]);cls.raw[section]['generate_visualizations']=False
        cls.raw['background_correction']['generate_visualizations']=True;cls.raw['background_correction']['visualization_settings']['figure_dpi']=50
        cls.path.write_text(yaml.safe_dump(cls.raw,sort_keys=False),encoding='utf-8');cls.dal=DALCore(cls.root)
        cls.dal.run_normalization(cls.path);cls.dal.run_contrast(cls.path);cls.dal.run_noise_reduction(cls.path)
        cls.protected={p:compute_file_sha256(p) for p in (cls.root/'dataset/processed').rglob('*') if p.is_file()}
        cls.validator=ConfigurationValidator(cls.root);cls.config=cls.validator.load_background_config(cls.path);cls.acq=cls.validator.load_acquisition_config(cls.path)
        cls.result=cls.dal.run_background(cls.path)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_coverage_figures_and_synthetic_isolation(self):
        self.assertEqual(len(self.result.pipeline_results),6);self.assertEqual(len(self.result.generated_visualizations),5)
        self.assertEqual(self.result.total_transformation_coverage,6*312);self.assertEqual(self.result.synthetic_transformations,78)
        self.assertEqual(self.result.fitted_states_count,0);self.assertEqual(self.result.test_images_accessed,0)
        for r in self.result.pipeline_results:
            self.assertEqual(r.train_processed_count,252);self.assertEqual(r.validation_processed_count,60);self.assertEqual(r.invalid_outputs_count,0)
            self.assertEqual(len(r.generated_artifacts),15);self.assertFalse((Path(r.output_dir)/'test_manifest.csv').exists())
    def test_all_independent_fixture_outputs(self):
        from Utilities.verify_phase5_5_outputs import verify_outputs
        r=verify_outputs(self.acq,self.config,self.root/'background_audit.json',progress_callback=lambda _:None)
        self.assertEqual(r['status'],'PASS');self.assertEqual(r['independent_outputs_compared'],1872)
        self.assertEqual(r['independent_exact_hashes']+r['tolerance_only_outputs'],1872);self.assertLessEqual(r['maximum_absolute_error_dn'],REFERENCE_ATOL)
    def test_reuse_no_decoding_and_immutable_files(self):
        paths=[Path(p) for r in self.result.pipeline_results for p in r.generated_artifacts]
        before={p:(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths}
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            result=self.dal.run_background(self.path);decode.assert_not_called()
        self.assertEqual(result.total_image_transformations,0);self.assertEqual(result.synthetic_transformations,0);self.assertEqual(result.reused_pipeline_count,6)
        self.assertEqual(result.comparison_fingerprint,self.result.comparison_fingerprint)
        self.assertEqual(before,{p:(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths})
    def test_cli_standalone_reuse(self):
        self.assertEqual(RUN.main(['--mode','preprocess-background','--pipeline',self.result.pipeline_results[0].pipeline_id,
            '--project-root',str(self.root),'--config',str(self.path)]),0)
    def test_corruption_and_incompatible_parameters_before_decode(self):
        for filename in ('train_manifest.csv','background_diagnostic_summary.json'):
            p=Path(self.result.pipeline_results[0].output_dir)/filename;original=p.read_bytes()
            try:
                p.write_bytes(original+b'corrupt')
                with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                    with self.assertRaises(RuntimeError):self.dal.run_background(self.path)
                    decode.assert_not_called()
            finally:p.write_bytes(original)
        p=Path(self.config.source.pipelines_config_path);original=p.read_bytes()
        try:
            data=yaml.safe_load(original);data['pipelines']['B1A_gaussian_k9_sigma2_v1']['steps'][0].update(kernel_size=15,sigma=3.)
            p.write_text(yaml.safe_dump(data),encoding='utf-8')
            with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                with self.assertRaises(RuntimeError):self.dal.run_background(self.path)
                decode.assert_not_called()
        finally:p.write_bytes(original)
    def test_incomplete_marker_repair_and_prior_artifacts(self):
        result=self.result.pipeline_results[-1];p=Path(result.output_dir)/'background_bundle_checksums.json';original=p.read_bytes()
        p.unlink()
        try:
            repaired=self.dal.run_background(self.path,target_pipelines=[result.pipeline_id])
            self.assertEqual(repaired.total_image_transformations,312);self.assertEqual(repaired.pipeline_results[0].preprocessing_fingerprint,result.preprocessing_fingerprint)
            checks=json.loads(p.read_text(encoding='utf-8'))
            self.assertEqual(set(checks['files']),set(json.loads(original)['files']))
            for name,sha in checks['files'].items():self.assertEqual(compute_file_sha256(p.parent/name),sha)
            # Runtime-bearing diagnostics may change on repair; output manifests must not.
            for name in ('train_manifest.csv','validation_manifest.csv'):
                self.assertEqual(checks['files'][name],json.loads(original)['files'][name])
        finally:
            if not p.exists():p.write_bytes(original)
        self.assertEqual(self.protected,{p:compute_file_sha256(p) for p in self.protected})
    def test_configuration_safeguards_and_no_chaining(self):
        original=self.path.read_bytes()
        try:
            for flag in ('dataset_fitting','clip_signed_outputs','normalization','augmentation','rgb_conversion','feature_extraction','model_training','allow_incompatible_overwrite'):
                raw=copy.deepcopy(self.raw);raw['background_correction'][flag]=True;self.path.write_text(yaml.safe_dump(raw),encoding='utf-8')
                with self.assertRaises(ConfigurationError):self.validator.load_background_config(self.path)
        finally:self.path.write_bytes(original)
        p=Path(self.config.source.pipelines_config_path);original=p.read_bytes()
        try:
            raw=yaml.safe_load(original);pid=self.result.pipeline_results[0].pipeline_id;raw['pipelines'][pid]['steps'].append(raw['pipelines']['N1_fixed_scale']['steps'][0])
            p.write_text(yaml.safe_dump(raw),encoding='utf-8')
            with self.assertRaises(ValueError):build_background_pipeline(self.config,pid)
        finally:p.write_bytes(original)
    def test_test_access_and_source_labels_preserved(self):
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path));loader,_,_,_=verify_dependencies(self.acq,self.config,registry)
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            with self.assertRaises(PermissionError):list(loader.iter_partition_samples('test'))
            decode.assert_not_called()
        self.assertEqual(self.protected,{p:compute_file_sha256(p) for p in self.protected})

if __name__=='__main__':unittest.main()
