"""Phase 5.3 equations, reference parity, boundaries, guards, persistence and core integration."""
from dataclasses import replace
from pathlib import Path
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import yaml
from Configuration.schema_validator import ConfigurationValidator,ConfigurationError
from DAL.Data_Preprocessing.Contrast_Enhancement.histogram_equalization import HistogramEqualizationOperation
from DAL.Data_Preprocessing.Contrast_Enhancement.clahe import CLAHEOperation,tile_geometry
from DAL.Data_Preprocessing.Contrast_Enhancement.gamma_correction import GammaCorrectionOperation
from DAL.Data_Preprocessing.Contrast_Enhancement.local_contrast_normalization import LocalContrastNormalizationOperation,local_moments
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_configuration import PIPELINE_OPERATIONS
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_artifact_repository import load_contrast_bundle,verify_dependencies,bundle_identity
from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_metrics import image_contrast_metrics
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import OperationRegistry,PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.pipeline_builder import build_contrast_pipeline
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from DAL.Data_Preprocessing.Normalization.fixed_range_scaling import FixedRangeScalingOperation
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.dal_core import DALCore
from Tests.test_phase5_2_normalization import _create_temp_phase52_workspace
from Utilities.contrast_reference import reference_transform,equalize_reference,clahe_reference,local_reference
from Utilities.hashing import compute_file_sha256
from Utilities.io_utils import atomic_write_json
from Utilities.phase_guard import assert_phase_approved,PhaseLockError
import RUN

ROOT=Path(__file__).resolve().parents[1]


class TestContrastMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=ConfigurationValidator(ROOT).load_contrast_config()
        cls.operations={pid:build_contrast_pipeline(cls.config,pid)[0] for pid in cls.config.active_pipelines}
        cls.x=np.random.default_rng(53).integers(0,256,(40,24),dtype=np.uint8)

    def test_equalization_cdf_min_and_constant_policy(self):
        op=HistogramEqualizationOperation()
        for x in [self.x,np.tile(np.array([10,10,20,30],np.uint8),240).reshape(40,24)]+[np.full((40,24),n,np.uint8) for n in (0,90,255)]:
            np.testing.assert_array_equal(op.transform(x),equalize_reference(x))
            np.testing.assert_array_equal(op.transform(x),(cv2.equalizeHist(x).astype(np.float64)/255).astype(np.float32))

    def test_clahe_independent_reference_all_prespecified_grids(self):
        rng=np.random.default_rng(5302)
        for grid,clip in [([2,2],2.),([3,5],2.),([2,2],4.)]:
            op=CLAHEOperation({'tile_grid':grid,'clip_limit':clip})
            for x in [np.full((40,24),0,np.uint8),np.full((40,24),120,np.uint8)]+[rng.integers(0,256,(40,24),dtype=np.uint8) for _ in range(12)]:
                np.testing.assert_array_equal(op.transform(x),clahe_reference(x,grid,clip))

    def test_clahe_padding_and_small_tile_counts(self):
        grid=[5,3];op=CLAHEOperation({'tile_grid':grid})
        self.assertEqual(op.geometry['padding_right_bottom'],[1,2])
        np.testing.assert_array_equal(op.transform(self.x),clahe_reference(self.x,grid,2.))
        self.assertEqual(tile_geometry((40,24),[2,2],2)['tile_pixels_wh'],[12,20])
        self.assertEqual(tile_geometry((40,24),[3,5],2)['tile_pixels_wh'],[8,8])
        self.assertEqual([tile_geometry((40,24),g,c)['effective_clip_bin_count'] for g,c in [([2,2],2),([3,5],2),([2,2],4)]],[1,1,3])

    def test_gamma_formula_identity_and_endpoints(self):
        for gamma in (.7,1.,1.3):
            y=GammaCorrectionOperation({'gamma':gamma}).transform(self.x)
            np.testing.assert_allclose(y,np.power(self.x.astype(np.float64)/255,gamma),rtol=0,atol=6e-8)
        np.testing.assert_array_equal(GammaCorrectionOperation({'gamma':1.}).transform(self.x),FixedRangeScalingOperation().transform(self.x))
        for val in (0,255):
            self.assertTrue(np.all(GammaCorrectionOperation().transform(np.full((40,24),val,np.uint8))==val/255))

    def test_gamma_strict_monotonicity_without_quantization(self):
        x=np.resize(np.arange(256,dtype=np.uint8),(40,24))
        for gamma in (.7,1.3):
            y=GammaCorrectionOperation({'gamma':gamma}).transform(x).ravel()[:256]
            self.assertTrue(np.all(np.diff(y)>0));self.assertEqual(np.unique(y).size,256)

    def test_local_mean_and_population_variance_against_explicit_neighborhoods(self):
        for w in (3,5,7):
            m,v=local_moments(self.x,w);r=w//2
            padded=np.pad(self.x,((r,r),(r,r)),mode='symmetric').astype(np.float64)
            for y,x in ((0,0),(39,23),(10,12),(0,23)):
                block=padded[y:y+w,x:x+w]
                self.assertAlmostEqual(m[y,x],block.mean(),places=12)
                self.assertAlmostEqual(v[y,x],block.var(ddof=0),places=9)
            np.testing.assert_array_equal(LocalContrastNormalizationOperation({'window_size':w}).transform(self.x),local_reference(self.x,w,.001))

    def test_local_uniform_near_uniform_and_negative_outputs(self):
        for w in (3,5,7):
            op=LocalContrastNormalizationOperation({'window_size':w})
            for value in (0,127,255):np.testing.assert_array_equal(op.transform(np.full((40,24),value,np.uint8)),np.zeros((40,24),np.float32))
            x=np.full((40,24),127,np.uint8);x[0,0]=128;x[20,12]=126
            y=op.transform(x);self.assertTrue(np.isfinite(y).all());self.assertLess(y.min(),0);self.assertGreater(y.max(),0)
            np.testing.assert_array_equal(y,local_reference(x,w,.001))

    def test_all_outputs_native_finite_immutable_and_repeatable(self):
        x=self.x.copy();original=x.tobytes();x.setflags(write=False)
        for op in self.operations.values():
            a=op.transform(x);b=op.transform(x)
            self.assertEqual(a.shape,(40,24));self.assertEqual(a.dtype,np.float32)
            self.assertTrue(np.isfinite(a).all());np.testing.assert_array_equal(a,b)
            self.assertEqual(x.tobytes(),original);np.testing.assert_array_equal(a,reference_transform(x,op.operation_name,op.params))

    def test_invalid_inputs_and_parameters_fail(self):
        for op in self.operations.values():
            for bad in (np.zeros((40,24,3),np.uint8),np.zeros((24,40),np.uint8),self.x.astype(np.float32)):
                with self.assertRaises(ValueError):op.transform(bad)
        for factory,params in [(GammaCorrectionOperation,{'gamma':0}),(GammaCorrectionOperation,{'gamma':float('nan')}),
                               (CLAHEOperation,{'tile_grid':[0,2]}),(CLAHEOperation,{'clip_limit':float('inf')}),
                               (LocalContrastNormalizationOperation,{'window_size':4}),(LocalContrastNormalizationOperation,{'epsilon':0}),
                               (LocalContrastNormalizationOperation,{'boundary':'wrap'}),(HistogramEqualizationOperation,{'nbins':64}),
                               (GammaCorrectionOperation,{'output_dtype':'uint8'}),(GammaCorrectionOperation,{'resize':True})]:
            with self.assertRaises(ValueError):factory(params)

    def test_diagnostics_entropy_scale_and_signed_michelson(self):
        a=image_contrast_metrics(self.x,self.x.astype(np.float32)/255)
        b=image_contrast_metrics(self.x,self.x.astype(np.float32)*2-300,bounded=False)
        self.assertAlmostEqual(a['shape_rms'],b['shape_rms'],places=7)
        self.assertAlmostEqual(a['shape_entropy_bits'],b['shape_entropy_bits'],places=7)
        self.assertIsNone(b['michelson']);self.assertIsNone(b['unit_one_fraction'])

    def test_registry_ids_and_later_phase_locks(self):
        self.assertEqual(len(self.operations),9);self.assertEqual(len({o.operation_id for o in self.operations.values()}),4)
        for op in self.operations.values():self.assertFalse(op.requires_fitting);self.assertEqual(op.fit_scope,'stateless')
        assert_phase_approved('5.3')
        assert_phase_approved('5.4')
        for phase in ['5']+[str(i) for i in range(6,14)]:
            with self.assertRaises(PhaseLockError):assert_phase_approved(phase)
        for name in ('tophat_bg_sub','white_tophat','resize_op'):
            with self.assertRaises(RuntimeError):OperationRegistry().instantiate(name)
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path))
        self.assertFalse(registry.get('P3').authorized);self.assertFalse(registry.get('P3').enabled)

    def test_previous_pipeline_definitions_and_normalization_config_unchanged(self):
        frozen=json.loads((ROOT/'Tests/fixtures/phase52_configuration_reference.json').read_text(encoding='utf-8'))
        old=frozen['pipelines'];old_cfg=frozen['base_config_sections']
        current=yaml.safe_load((ROOT/'Configuration/preprocessing_pipelines.yaml').read_text())['pipelines']
        for key,value in old.items():self.assertEqual(current[key],value)
        self.assertEqual(ConfigurationValidator(ROOT).load_base_config()['normalization'],old_cfg['normalization'])

    def test_variant_parameters_are_independent(self):
        gamma=GammaCorrectionOperation({'gamma':.8})
        self.assertEqual(gamma.params['gamma'],.8)
        self.assertEqual(self.operations['C3B_gamma_1_3'].params['gamma'],1.3)
        self.assertEqual(self.operations['C2A_clahe_grid2x2_clip2'].params['clip_limit'],2.)
        self.assertEqual(self.operations['C2C_clahe_grid2x2_clip4'].params['clip_limit'],4.)
        for pid,op in self.operations.items():
            self.assertEqual(op.input_representation['dtype'],'uint8')
            np.testing.assert_array_equal(op.transform(self.x),reference_transform(self.x,op.operation_name,op.params))

    def test_import_order_fresh_process(self):
        for code in ('from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import OperationRegistry; import RUN',
                     'from DAL.Data_Preprocessing.Contrast_Enhancement.contrast_service import ContrastService; from DAL.dal_core import DALCore'):
            result=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_atomic_json_failed_replace_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'artifact.json';atomic_write_json(path,{'version':1});original=path.read_bytes()
            with patch('Utilities.io_utils.os.replace',side_effect=OSError('simulated interruption')):
                with self.assertRaises(OSError):atomic_write_json(path,{'version':2})
            self.assertEqual(path.read_bytes(),original);self.assertEqual(list(Path(tmp).iterdir()),[path])


class TestContrastIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root,cls.path,cls.raw=_create_temp_phase52_workspace(Path(cls.tmp.name))
        cls.raw['normalization']['generate_visualizations']=False
        cls.raw['contrast_enhancement']=copy.deepcopy(ConfigurationValidator(ROOT).load_base_config()['contrast_enhancement'])
        cls.raw['contrast_enhancement']['visualization_settings']['figure_dpi']=60
        cls.path.write_text(yaml.safe_dump(cls.raw,sort_keys=False),encoding='utf-8')
        cls.dal=DALCore(cls.root);cls.normalization=cls.dal.run_normalization(cls.path)
        cls.validator=ConfigurationValidator(cls.root);cls.config=cls.validator.load_contrast_config(cls.path)
        cls.acq=cls.validator.load_acquisition_config(cls.path)
        cls.result=cls.dal.run_contrast(cls.path)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_nine_independent_pipelines_coverage_hashes_and_visualizations(self):
        self.assertEqual(len(self.result.pipeline_results),9);self.assertEqual(self.result.fitted_states_count,0)
        self.assertEqual(self.result.test_images_accessed,0);self.assertEqual(len(self.result.generated_visualizations),14)
        n=sum((self.result.pipeline_results[0].train_processed_count,self.result.pipeline_results[0].validation_processed_count))
        self.assertEqual(self.result.total_image_transformations,9*n)
        loader,bundle,fps,report=verify_dependencies(self.acq,self.config,PipelineRegistry(Path(self.config.source.pipelines_config_path)))
        refs={'train':bundle.train_refs,'validation':bundle.validation_refs}
        arrays={part:list(loader.iter_partition_samples(part)) for part in refs}
        from DAL.Data_Preprocessing.Normalization.normalization_integrity import read_rows
        from Utilities.hashing import compute_bytes_sha256
        for result in self.result.pipeline_results:
            op,entry=build_contrast_pipeline(self.config,result.pipeline_id)
            self.assertEqual(result.invalid_outputs_count,0)
            self.assertEqual(len(result.generated_artifacts),13)
            for part in refs:
                rows=read_rows(Path(result.output_dir)/(part+'_manifest.csv'))
                self.assertEqual(len(rows),len(refs[part]))
                for row,(ref,x) in zip(rows,arrays[part]):
                    expected=reference_transform(x,op.operation_name,op.params)
                    self.assertEqual(compute_bytes_sha256(expected.astype('<f4').tobytes()),row['output_sha256'])
                    self.assertEqual(ref.original_class_name,row['original_class_name'])

    def test_reuse_core_and_cli_preserve_bundles(self):
        paths=[Path(p) for r in self.result.pipeline_results for p in r.generated_artifacts]
        before={str(p):(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths}
        repeated=self.dal.run_contrast(self.path)
        self.assertEqual(repeated.total_image_transformations,0);self.assertEqual(repeated.reused_pipeline_count,9)
        self.assertEqual(repeated.comparison_fingerprint,self.result.comparison_fingerprint)
        self.assertEqual(RUN.main(['--mode','preprocess-contrast','--pipeline','C2A_clahe_grid2x2_clip2','--project-root',str(self.root),'--config',str(self.path)]),0)
        self.assertEqual(before,{str(p):(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths})
        self.assertTrue((Path(self.result.comparison_dir)/'selected/C2A_clahe_grid2x2_clip2/execution_summary.json').exists())

    def test_forbidden_config_and_chained_pipeline_rejected(self):
        original=self.path.read_bytes()
        try:
            for field in ('dataset_level_fitting','augmentation','resizing','rgb_conversion','allow_incompatible_overwrite','noise_reduction','background_correction','feature_extraction','model_training'):
                data=copy.deepcopy(self.raw);data['contrast_enhancement'][field]=True
                self.path.write_text(yaml.safe_dump(data),encoding='utf-8')
                with self.assertRaises(ConfigurationError):self.validator.load_contrast_config(self.path)
            data=copy.deepcopy(self.raw);data['contrast_enhancement']['partition_access']['test']=True
            self.path.write_text(yaml.safe_dump(data),encoding='utf-8')
            with self.assertRaises(ConfigurationError):self.validator.load_contrast_config(self.path)
        finally:self.path.write_bytes(original)
        path=Path(self.config.source.pipelines_config_path);original=path.read_bytes()
        try:
            data=yaml.safe_load(original);data['pipelines']['C1_histogram_equalization']['steps'].append(data['pipelines']['N1_fixed_scale']['steps'][0])
            path.write_text(yaml.safe_dump(data),encoding='utf-8')
            with self.assertRaises(ValueError):build_contrast_pipeline(self.config,'C1_histogram_equalization')
        finally:path.write_bytes(original)

    def test_corruption_and_incompatible_overwrite_rejected_before_decode(self):
        result=self.result.pipeline_results[0];path=Path(result.output_dir)/'train_manifest.csv';original=path.read_bytes()
        try:
            path.write_bytes(original+b'corruption')
            with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                with self.assertRaises(RuntimeError):self.dal.run_contrast(self.path,target_pipelines=[result.pipeline_id])
                decode.assert_not_called()
        finally:path.write_bytes(original)
        pipeline=Path(self.config.source.pipelines_config_path);original=pipeline.read_bytes()
        try:
            data=yaml.safe_load(original);data['pipelines']['C3A_gamma_0_7']['steps'][0]['gamma']=.8
            pipeline.write_text(yaml.safe_dump(data),encoding='utf-8')
            with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                with self.assertRaises(RuntimeError):self.dal.run_contrast(self.path,target_pipelines=['C3A_gamma_0_7'])
                decode.assert_not_called()
        finally:pipeline.write_bytes(original)

    def test_test_loader_and_tampered_source_block_before_decode(self):
        loader=PartitionAwareLoader(self.acq,NormalizationService._to_loader_proxy(self.config.source))
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            with self.assertRaises(PermissionError):list(loader.iter_partition_samples('test'))
            decode.assert_not_called()
        path=Path(self.config.source.source_split_dir)/'train_manifest.csv';original=path.read_bytes()
        try:
            path.write_bytes(original.replace(b'No-Anomaly',b'Altered-Label',1))
            with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                with self.assertRaises(RuntimeError):self.dal.run_contrast(self.path)
                decode.assert_not_called()
        finally:path.write_bytes(original)

    def test_missing_compatible_artifact_is_repaired_without_fitted_states(self):
        result=self.result.pipeline_results[-1];path=Path(result.output_dir)/'numerical_validation.csv';original=path.read_bytes()
        try:
            path.unlink()
            repaired=self.dal.run_contrast(self.path,target_pipelines=[result.pipeline_id])
            self.assertEqual(repaired.total_image_transformations,result.train_processed_count+result.validation_processed_count)
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(repaired.pipeline_results[0].preprocessing_fingerprint,result.preprocessing_fingerprint)
            self.assertFalse((Path(result.output_dir)/'fitted_states').exists())
        finally:
            if not path.exists():path.write_bytes(original)


if __name__=='__main__':unittest.main()
