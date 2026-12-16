"""Phase 5.4 mathematical, synthetic, integrity, compatibility and CLI acceptance."""
from dataclasses import replace
from pathlib import Path
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import yaml
from numpy.lib.stride_tricks import sliding_window_view
from Configuration.schema_validator import ConfigurationValidator,ConfigurationError
from DAL.dal_core import DALCore
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import OperationRegistry,PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.noise_pipeline_builder import build_noise_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_artifact_repository import (
    verify_dependencies,bundle_identity,load_noise_bundle,persist_noise_bundle)
from DAL.Data_Preprocessing.Noise_Reduction.gaussian_filter import gaussian_kernel,GaussianFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.mean_filter import MeanFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.median_filter import MedianFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.bilateral_filter import BilateralFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.wiener_filter import WienerFilterOperation
from DAL.Data_Preprocessing.Noise_Reduction.non_local_means import NonLocalMeansOperation
from DAL.Data_Preprocessing.Noise_Reduction.synthetic_validation import clean_fixtures,fixture_inputs,restoration_metrics,ssim,run_synthetic
from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_metrics import image_metrics
from Tests.test_phase5_2_normalization import _create_temp_phase52_workspace
from Utilities.noise_reference import reference_transform,REFERENCE_ATOL
from Utilities.phase_guard import assert_phase_approved,PhaseLockError
from Utilities.hashing import compute_file_sha256,compute_bytes_sha256
from Utilities.io_utils import atomic_write_json
import RUN

ROOT=Path(__file__).resolve().parents[1]

class TestNoiseMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=ConfigurationValidator(ROOT).load_noise_reduction_config()
        cls.operations={pid:build_noise_pipeline(cls.config,pid)[0] for pid in cls.config.active_pipelines}
        cls.x=np.random.default_rng(54).integers(0,256,(40,24),dtype=np.uint8)

    def test_mean_explicit_neighborhoods_and_fractional_output(self):
        y=MeanFilterOperation().transform(self.x);pad=np.pad(self.x,1,mode='symmetric')
        for row,col in [(0,0),(39,23),(0,23),(21,12)]:
            self.assertAlmostEqual(float(y[row,col]),float(pad[row:row+3,col:col+3].mean()),delta=1.6e-5)
        self.assertTrue(np.any(y!=np.rint(y)))

    def test_gaussian_normalized_coefficients_and_reference(self):
        for sigma in (.5,.8):
            k=gaussian_kernel(sigma);self.assertAlmostEqual(float(k.sum()),1.,places=15)
            self.assertEqual(k[0],k[2]);self.assertGreater(k[1],k[0])
            op=GaussianFilterOperation({'sigma':sigma})
            np.testing.assert_allclose(op.transform(self.x),reference_transform(self.x,op.operation_name,op.params),atol=REFERENCE_ATOL,rtol=0)

    def test_median_order_statistic_and_edges(self):
        y=MedianFilterOperation().transform(self.x);pad=np.pad(self.x,1,mode='symmetric')
        for row,col in [(0,0),(39,23),(0,23),(10,12)]:self.assertEqual(y[row,col],np.sort(pad[row:row+3,col:col+3].ravel())[4])

    def test_bilateral_manual_disk_weights_and_reflected_corner(self):
        op=BilateralFilterOperation();y=op.transform(self.x);pad=np.pad(self.x.astype(float),1,mode='symmetric')
        for row,col in [(0,0),(39,23),(10,12)]:
            values=[];weights=[]
            for dy,dx in [(-1,0),(0,-1),(0,0),(0,1),(1,0)]:
                value=pad[row+1+dy,col+1+dx];values.append(value)
                weights.append(np.exp(-(dy*dy+dx*dx)/2-(value-float(self.x[row,col]))**2/200))
            self.assertAlmostEqual(y[row,col],np.dot(weights,values)/sum(weights),delta=REFERENCE_ATOL)

    def test_wiener_zero_variance_and_adaptive_formula(self):
        op=WienerFilterOperation()
        for value in (0,127,255):np.testing.assert_array_equal(op.transform(np.full((40,24),value,np.uint8)),np.full((40,24),value,np.float32))
        x=np.full((40,24),127,np.uint8);x[0,0]=128;x[20,12]=126
        np.testing.assert_allclose(op.transform(x),reference_transform(x,op.operation_name,op.params),rtol=0,atol=REFERENCE_ATOL)
        self.assertFalse(op.requires_fitting);self.assertEqual(op.fit_scope,'stateless')

    def test_nlm_patch_search_convention_and_reference(self):
        op=NonLocalMeansOperation();self.assertEqual((op.params['patch_size'],op.params['search_size'],op.params['h']),(3,7,3.))
        for x in [self.x,clean_fixtures()['smooth_gradient'],clean_fixtures()['pv_cell_grid']]:
            np.testing.assert_allclose(op.transform(x),reference_transform(x,op.operation_name,op.params),rtol=0,atol=REFERENCE_ATOL)

    def test_all_constant_images_preserved(self):
        for op in self.operations.values():
            for value in (0,1,100,254,255):
                x=np.full((40,24),value,np.uint8);np.testing.assert_array_equal(op.transform(x),x.astype(np.float32))

    def test_native_outputs_immutable_convex_and_deterministic(self):
        x=self.x.copy();before=x.tobytes();x.setflags(write=False)
        for op in self.operations.values():
            y=op.transform(x);self.assertEqual(y.shape,(40,24));self.assertEqual(y.dtype,np.float32)
            self.assertTrue(np.isfinite(y).all());self.assertGreaterEqual(y.min(),x.min());self.assertLessEqual(y.max(),x.max())
            self.assertEqual(y.tobytes(),op.transform(x).tobytes());self.assertEqual(x.tobytes(),before)

    def test_invalid_inputs_and_parameter_rejection(self):
        for op in self.operations.values():
            for x in (self.x.astype(float),np.zeros((40,24,3),np.uint8),np.zeros((24,40),np.uint8)):
                with self.assertRaises(ValueError):op.transform(x)
        for cls,params in [(MeanFilterOperation,{'kernel_size':5}),(MedianFilterOperation,{'boundary':'mirror'}),
            (GaussianFilterOperation,{'sigma':float('nan')}),(GaussianFilterOperation,{'sigma':1e-300}),
            (BilateralFilterOperation,{'diameter':5}),(BilateralFilterOperation,{'sigma_color':0}),
            (NonLocalMeansOperation,{'search_size':21}),(NonLocalMeansOperation,{'patch_size':7}),
            (NonLocalMeansOperation,{'h':1e-300}),(WienerFilterOperation,{'noise_variance':'global'}),
            (MeanFilterOperation,{'output_dtype':'uint8'}),(MeanFilterOperation,{'precision':'float32'}),
            (MeanFilterOperation,{'resize':True})]:
            with self.assertRaises(ValueError):cls(params)

    def test_independent_references_random_and_boundary_fixtures(self):
        rng=np.random.default_rng(5401)
        for x in [rng.integers(0,256,(40,24),dtype=np.uint8) for _ in range(6)]+list(clean_fixtures().values()):
            for op in self.operations.values():
                np.testing.assert_allclose(op.transform(x),reference_transform(x,op.operation_name,op.params),rtol=0,atol=REFERENCE_ATOL)

    def test_synthetic_seed_isolation_and_protocol(self):
        first=fixture_inputs(self.config.synthetic_validation);second=fixture_inputs(self.config.synthetic_validation)
        self.assertEqual(len(first),33);self.assertEqual(len(clean_fixtures()),11)
        for a,b in zip(first,second):
            self.assertEqual(a[:3],b[:3]);np.testing.assert_array_equal(a[3],b[3]);np.testing.assert_array_equal(a[4],b[4])
            self.assertEqual(a[4].dtype,np.uint8);self.assertEqual(a[4].shape,(40,24))

    def test_reference_error_metrics_and_infinite_psnr(self):
        clean=np.full((40,24),100,np.uint8);noisy=np.full((40,24),103,np.uint8)
        r=restoration_metrics(clean,noisy,noisy.astype(np.float32))
        self.assertEqual(r['mae_dn'],3);self.assertEqual(r['mse_dn2'],9);self.assertEqual(r['rmse_dn'],3)
        self.assertAlmostEqual(r['psnr_db'],20*np.log10(255/3))
        perfect=restoration_metrics(clean,noisy,clean.astype(np.float32))
        self.assertEqual(perfect['ssim'],1);self.assertTrue(perfect['psnr_is_infinite']);self.assertIsNone(perfect['psnr_db'])

    def test_ssim_independent_uniform_population_calculation(self):
        a=self.x.astype(float);b=MeanFilterOperation().transform(self.x).astype(float)
        pa=sliding_window_view(np.pad(a,3,mode='symmetric'),(7,7));pb=sliding_window_view(np.pad(b,3,mode='symmetric'),(7,7))
        ma=pa.mean(axis=(-2,-1));mb=pb.mean(axis=(-2,-1));va=pa.var(axis=(-2,-1));vb=pb.var(axis=(-2,-1))
        cov=((pa-ma[...,None,None])*(pb-mb[...,None,None])).mean(axis=(-2,-1));c1=2.55**2;c2=7.65**2
        expected=np.mean((2*ma*mb+c1)*(2*cov+c2)/((ma*ma+mb*mb+c1)*(va+vb+c2)))
        self.assertAlmostEqual(ssim(a,b),expected,places=12)

    def test_impulse_and_thin_line_attenuation_are_measured(self):
        f=clean_fixtures();imp=f['bright_impulse'];line=f['thin_bright_line']
        self.assertAlmostEqual((MeanFilterOperation().transform(imp)[20,12]-100)/120,1/9,places=6)
        self.assertEqual(MedianFilterOperation().transform(imp)[20,12],100)
        self.assertTrue(np.all(MedianFilterOperation().transform(line)==100))
        for sigma in (.5,.8):
            y=GaussianFilterOperation({'sigma':sigma}).transform(imp)
            self.assertAlmostEqual((y[20,12]-100)/120,gaussian_kernel(sigma)[1]**2,places=6)

    def test_known_noise_suppression_does_not_erase_all_patterns(self):
        clean=np.full((40,24),100,np.uint8);noisy=clean.copy();noisy[10,10]=255;noisy[25,15]=0
        np.testing.assert_array_equal(MedianFilterOperation().transform(noisy),clean.astype(np.float32))
        for cls in (BilateralFilterOperation,NonLocalMeansOperation):
            y=cls().transform(clean_fixtures()['bright_impulse']);self.assertGreater(y[20,12],219.9)
        gaussian=[r for r in fixture_inputs(self.config.synthetic_validation) if r[0]=='constant' and r[1]=='gaussian'][0]
        self.assertLess(np.mean((MeanFilterOperation().transform(gaussian[4])-100)**2),np.mean((gaussian[4].astype(float)-100)**2))

    def test_real_metrics_use_native_scale_and_no_quality_claim(self):
        row=image_metrics(self.x,self.x.astype(np.float32))
        self.assertEqual(row['edge_strength_retention'],1);self.assertEqual(row['peak_contrast_retention'],1)
        self.assertEqual(row['change_rmse_dn'],0);self.assertNotIn('psnr_db',row)
        self.assertGreaterEqual(row['entropy_32bins_bits'],0);self.assertLessEqual(row['entropy_32bins_bits'],5)

    def test_registry_independence_and_later_locks(self):
        self.assertEqual(len(self.operations),8);self.assertEqual(len({o.operation_id for o in self.operations.values()}),6)
        assert_phase_approved('5.4')
        for phase in ['5']+[str(i) for i in range(6,14)]:
            with self.assertRaises(PhaseLockError):assert_phase_approved(phase)
        for name in ('tophat_bg_sub','white_tophat','resize_op','sobel_mag','unsharp_mask'):
            with self.assertRaises(RuntimeError):OperationRegistry().instantiate(name)
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path))
        self.assertFalse(registry.get('P2').authorized);self.assertFalse(registry.get('P2').enabled)
        self.assertNotEqual(self.operations['D2A_gaussian_3x3_sigma0_5'].get_fingerprint(),self.operations['D2B_gaussian_3x3_sigma0_8'].get_fingerprint())

    def test_prior_definitions_and_hash_bound_sources_preserved(self):
        frozen=json.loads((ROOT/'Tests/fixtures/phase53_configuration_reference.json').read_text())
        current=yaml.safe_load((ROOT/'Configuration/preprocessing_pipelines.yaml').read_text())['pipelines']
        for key,value in frozen['pipelines'].items():self.assertEqual(current[key],value)
        base=ConfigurationValidator(ROOT).load_base_config()
        for key,value in frozen['base_config_sections'].items():self.assertEqual(base[key],value)
        for name,sha in frozen['hash_bound_sources'].items():self.assertEqual(compute_file_sha256(ROOT/name),sha)

    def test_import_order_and_atomic_writer(self):
        for code in ('from DAL.Data_Preprocessing.Noise_Reduction.noise_reduction_service import NoiseReductionService; import RUN',
                     'from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import OperationRegistry; from DAL.dal_core import DALCore'):
            p=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True);self.assertEqual(p.returncode,0,p.stderr)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'marker.json';atomic_write_json(path,{'old':True});before=path.read_bytes()
            with patch('Utilities.io_utils.os.replace',side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):atomic_write_json(path,{'new':True})
            self.assertEqual(path.read_bytes(),before);self.assertEqual(list(Path(temp).iterdir()),[path])

class TestNoiseIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root,cls.path,cls.raw=_create_temp_phase52_workspace(Path(cls.tmp.name))
        base=ConfigurationValidator(ROOT).load_base_config();cls.raw['normalization']['generate_visualizations']=False
        for section in ('contrast_enhancement','noise_reduction'):cls.raw[section]=copy.deepcopy(base[section])
        cls.raw['contrast_enhancement']['generate_visualizations']=False
        cls.raw['noise_reduction']['visualization_settings']['figure_dpi']=60
        cls.path.write_text(yaml.safe_dump(cls.raw,sort_keys=False),encoding='utf-8')
        cls.dal=DALCore(cls.root);cls.dal.run_normalization(cls.path);cls.dal.run_contrast(cls.path)
        cls.protected={p:compute_file_sha256(p) for p in (cls.root/'dataset/processed').rglob('*') if p.is_file()}
        cls.validator=ConfigurationValidator(cls.root);cls.config=cls.validator.load_noise_reduction_config(cls.path)
        cls.acq=cls.validator.load_acquisition_config(cls.path);cls.result=cls.dal.run_noise_reduction(cls.path)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_all_coverage_synthetic_isolation_and_figures(self):
        self.assertEqual(len(self.result.pipeline_results),8);self.assertEqual(len(self.result.generated_visualizations),16)
        self.assertEqual(self.result.fitted_states_count,0);self.assertEqual(self.result.test_images_accessed,0)
        self.assertEqual(self.result.synthetic_transformations,264)
        n=self.result.pipeline_results[0].train_processed_count+self.result.pipeline_results[0].validation_processed_count
        self.assertEqual(self.result.total_transformation_coverage,8*n)
        for result in self.result.pipeline_results:
            self.assertEqual(result.invalid_outputs_count,0);self.assertEqual(result.deterministic_checks,n)
            self.assertEqual(len(result.generated_artifacts),15)
            self.assertFalse((Path(result.output_dir)/'test_manifest.csv').exists())
            self.assertFalse((Path(result.output_dir)/'fitted_states').exists())
            self.assertEqual(len(list(Path(result.output_dir).iterdir())),15)

    def test_every_fixture_production_hash_and_reference(self):
        from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_rows
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path))
        loader,bundle,fps,_=verify_dependencies(self.acq,self.config,registry)
        arrays={part:list(loader.iter_partition_samples(part)) for part in ('train','validation')}
        for result in self.result.pipeline_results:
            op,entry=build_noise_pipeline(self.config,result.pipeline_id,registry)
            payload=load_noise_bundle(result.output_dir,bundle_identity(self.config,entry,op,fps),bundle.train_refs,bundle.validation_refs)
            self.assertIsNotNone(payload)
            for partition in arrays:
                rows=read_rows(Path(result.output_dir)/(partition+'_manifest.csv'))
                self.assertEqual(len(rows),len(arrays[partition]))
                for row,(ref,x) in zip(rows,arrays[partition]):
                    y=op.transform(x);z=reference_transform(x,op.operation_name,op.params)
                    self.assertEqual(compute_bytes_sha256(y.astype('<f4').tobytes()),row['output_sha256'])
                    np.testing.assert_allclose(y,z,atol=REFERENCE_ATOL,rtol=0)
                    self.assertEqual(row['original_class_name'],ref.original_class_name)
                    self.assertFalse(row['original_sample_id'].startswith('synthetic'))

    def test_verified_reuse_and_standalone_cli(self):
        paths=[Path(p) for result in self.result.pipeline_results for p in result.generated_artifacts]
        before={p:(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths}
        repeated=self.dal.run_noise_reduction(self.path)
        self.assertEqual(repeated.total_image_transformations,0);self.assertEqual(repeated.synthetic_transformations,0)
        self.assertEqual(repeated.reused_pipeline_count,8);self.assertEqual(repeated.comparison_fingerprint,self.result.comparison_fingerprint)
        self.assertEqual(RUN.main(['--mode','preprocess-denoising','--pipeline','D4A_bilateral_d3_color10_space1','--project-root',str(self.root),'--config',str(self.path)]),0)
        self.assertEqual(before,{p:(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths})

    def test_independent_audit_distinguishes_hash_and_numeric_agreement(self):
        from Utilities.verify_phase5_4_outputs import verify_outputs
        report=verify_outputs(self.acq,self.config,self.root/'independent_noise_audit.json',progress_callback=lambda message:None)
        self.assertEqual(report['status'],'PASS')
        self.assertEqual(report['independent_outputs_compared'],self.result.total_transformation_coverage)
        self.assertEqual(report['production_hashes_reproduced'],report['independent_outputs_compared'])
        self.assertEqual(report['independent_exact_hashes']+report['tolerance_only_outputs'],report['independent_outputs_compared'])
        self.assertLessEqual(report['maximum_absolute_error_dn'],REFERENCE_ATOL)

    def test_forbidden_config_and_chaining(self):
        before=self.path.read_bytes()
        try:
            for field in ('normalization','contrast_enhancement','dataset_level_fitting','augmentation','resizing','rgb_conversion','allow_incompatible_overwrite','background_correction','feature_extraction','model_training'):
                data=copy.deepcopy(self.raw);data['noise_reduction'][field]=True
                self.path.write_text(yaml.safe_dump(data),encoding='utf-8')
                with self.assertRaises(ConfigurationError):self.validator.load_noise_reduction_config(self.path)
            for access in ({'train':True,'validation':True,'test':True},{'train':1,'validation':True,'test':False}):
                data=copy.deepcopy(self.raw);data['noise_reduction']['partition_access']=access
                self.path.write_text(yaml.safe_dump(data),encoding='utf-8')
                with self.assertRaises(ConfigurationError):self.validator.load_noise_reduction_config(self.path)
        finally:self.path.write_bytes(before)
        path=Path(self.config.source.pipelines_config_path);before=path.read_bytes()
        try:
            data=yaml.safe_load(before);data['pipelines']['D1_mean_3x3']['steps'].append(data['pipelines']['N1_fixed_scale']['steps'][0])
            path.write_text(yaml.safe_dump(data),encoding='utf-8')
            with self.assertRaises(ValueError):build_noise_pipeline(self.config,'D1_mean_3x3')
        finally:path.write_bytes(before)

    def test_corruption_and_incompatible_config_before_decode(self):
        result=self.result.pipeline_results[0]
        for name in ('train_manifest.csv','noise_reduction_diagnostic_summary.json'):
            path=Path(result.output_dir)/name;before=path.read_bytes()
            try:
                path.write_bytes(before+b'corrupt')
                with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                    with self.assertRaises(RuntimeError):self.dal.run_noise_reduction(self.path,target_pipelines=[result.pipeline_id])
                    decode.assert_not_called()
            finally:path.write_bytes(before)
        path=Path(self.config.source.pipelines_config_path);before=path.read_bytes()
        try:
            data=yaml.safe_load(before);data['pipelines']['D2A_gaussian_3x3_sigma0_5']['steps'][0]['sigma']=.6
            path.write_text(yaml.safe_dump(data),encoding='utf-8')
            with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                with self.assertRaises(RuntimeError):self.dal.run_noise_reduction(self.path,target_pipelines=['D2A_gaussian_3x3_sigma0_5'])
                decode.assert_not_called()
        finally:path.write_bytes(before)

    def test_test_access_and_changed_source_labels_blocked(self):
        loader=PartitionAwareLoader(self.acq,NormalizationService._to_loader_proxy(self.config.source))
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            with self.assertRaises(PermissionError):list(loader.iter_partition_samples('test'))
            decode.assert_not_called()
        path=Path(self.config.source.source_split_dir)/'train_manifest.csv';before=path.read_bytes()
        try:
            path.write_bytes(before.replace(b'No-Anomaly',b'Changed-Label',1))
            with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                with self.assertRaises(RuntimeError):self.dal.run_noise_reduction(self.path)
                decode.assert_not_called()
        finally:path.write_bytes(before)

    def test_missing_completion_marker_repaired_with_stable_fingerprint(self):
        result=self.result.pipeline_results[-1];path=Path(result.output_dir)/'noise_bundle_checksums.json'
        path.unlink()
        repaired=self.dal.run_noise_reduction(self.path,target_pipelines=[result.pipeline_id])
        self.assertTrue(path.exists());self.assertEqual(repaired.total_image_transformations,result.train_processed_count+result.validation_processed_count)
        self.assertEqual(repaired.pipeline_results[0].preprocessing_fingerprint,result.preprocessing_fingerprint)

    def test_persistence_direct_incompatible_overwrite_rejected(self):
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path));loader,bundle,fps,_=verify_dependencies(self.acq,self.config,registry)
        result=self.result.pipeline_results[0];op,entry=build_noise_pipeline(self.config,result.pipeline_id,registry)
        identity=bundle_identity(self.config,entry,op,fps)
        payload=load_noise_bundle(result.output_dir,identity,bundle.train_refs,bundle.validation_refs)
        payload['result']=replace(payload['result'],preprocessing_fingerprint='incompatible')
        before=compute_file_sha256(Path(result.output_dir)/'preprocessing_metadata.json')
        with self.assertRaises(RuntimeError):persist_noise_bundle(result.output_dir,identity,op,entry,[],[],payload,bundle.test_access_audit)
        self.assertEqual(before,compute_file_sha256(Path(result.output_dir)/'preprocessing_metadata.json'))

    def test_previous_processed_artifacts_unchanged(self):
        for path,sha in self.protected.items():self.assertEqual(compute_file_sha256(path),sha)

if __name__=='__main__':unittest.main()
