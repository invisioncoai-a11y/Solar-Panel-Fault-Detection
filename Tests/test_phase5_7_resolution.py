"""Interpolation mathematics, representation semantics, bounded execution and integrity."""
from pathlib import Path
import copy,json,subprocess,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import yaml
import RUN
from Configuration.schema_validator import ConfigurationValidator,ConfigurationError
from DAL.dal_core import DALCore
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_operations import PIPELINES,resize_float,validity_mask
from DAL.Data_Preprocessing.Resolution_Transformation.resolution_configuration import build_resolution,verify_dependencies
from DAL.Data_Preprocessing.Resolution_Transformation.synthetic_validation import fixtures,run_synthetic
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry,OperationRegistry
from DAL.Data_Preprocessing.Pipeline_Management import representation_artifact_repository as repo
from Utilities.resolution_reference import resolution_reference,ABSOLUTE_TOLERANCE_DN,cubic_kernel
from Utilities.hashing import compute_file_sha256
from Utilities.phase_guard import assert_phase_approved,PhaseLockError
from Tests.test_phase5_2_normalization import _create_temp_phase52_workspace
ROOT=Path(__file__).resolve().parents[1]

class TestResolutionMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.ops={pid:kind() for pid,kind in PIPELINES.items()}
    def test_five_independent_gray_outputs(self):
        self.assertEqual(len(self.ops),5)
        for op in self.ops.values():
            self.assertEqual(op.output_representation['channels'],1);self.assertEqual(op.output_representation['dtype'],'float32');self.assertFalse(op.requires_fitting)
    def test_nearest_exact_two_by_two_replication(self):
        x=np.arange(960,dtype=np.uint16).reshape(40,24).astype(np.uint8)
        np.testing.assert_array_equal(self.ops['S1_nearest_80x48_v1'].transform(x),np.repeat(np.repeat(x,2,0),2,1))
    def test_bilinear_known_half_pixel_weights(self):
        x=np.zeros((40,24),np.uint8);x[10,10]=160
        y=self.ops['S2_bilinear_80x48_v1'].transform(x)
        np.testing.assert_array_equal(y[19:23,19:23],160*np.outer([.25,.75,.75,.25],[.25,.75,.75,.25]))
    def test_bilinear_replicated_border(self):
        x=np.zeros((40,24),np.uint8);x[0,0]=160;y=self.ops['S2_bilinear_80x48_v1'].transform(x)
        self.assertEqual(y[0,0],160);self.assertEqual(y[0,1],120);self.assertEqual(y[1,1],90)
    def test_linear_coordinate_ramp_interior(self):
        yy,xx=np.indices((40,24));x=(4*yy+2*xx).astype(np.uint8)
        for pid in ('S2_bilinear_80x48_v1','S4_bilinear_224square_v1','S5_bilinear_224pad_v1'):
            op=self.ops[pid];out=op.transform(x);h,w=op.output_representation['content_shape'];content=out[:,45:179] if op.padded else out
            ys=(np.arange(h)+.5)*40/h-.5;xs=(np.arange(w)+.5)*24/w-.5;expected=4*ys[:,None]+2*xs[None,:]
            keep=(ys[:,None]>=0)&(ys[:,None]<=39)&(xs[None,:]>=0)&(xs[None,:]<=23)
            np.testing.assert_allclose(content[keep],expected[keep],rtol=0,atol=ABSOLUTE_TOLERANCE_DN)
    def test_cubic_kernel_known_values(self):
        np.testing.assert_array_equal(cubic_kernel(np.array([0.,1.,2.])),[1.,0.,0.])
        self.assertEqual(float(cubic_kernel(np.array(.5))),.59375);self.assertEqual(float(cubic_kernel(np.array(1.5))),-.09375)
    def test_cubic_overshoot_is_retained(self):
        x=np.zeros((40,24),np.uint8);x[:,12:]=255;y=self.ops['S3_bicubic_80x48_v1'].transform(x)
        self.assertLess(y.min(),0);self.assertGreater(y.max(),255)
        np.testing.assert_array_equal(y,resolution_reference(x,'S3_bicubic_80x48_v1'))
    def test_constant_content_and_fixed_padding(self):
        for value in (0,120,255):
            x=np.full((40,24),value,np.uint8)
            for op in self.ops.values():
                y=op.transform(x);valid=validity_mask(op.output_representation)
                np.testing.assert_allclose(y[valid],value,rtol=0,atol=ABSOLUTE_TOLERANCE_DN);self.assertTrue(np.all(y[~valid]==0))
    def test_padding_exact_geometry_and_hash(self):
        op=self.ops['S5_bilinear_224pad_v1'];valid=validity_mask(op.output_representation)
        self.assertEqual(op.output_representation['valid_content_rect_y0_x0_y1_x1'],[0,45,224,179]);self.assertEqual(valid.sum(),30016)
        self.assertEqual((~valid).sum(),20160);self.assertFalse(valid[:,:45].any());self.assertTrue(valid[:,45:179].all());self.assertFalse(valid[:,179:].any())
        self.assertEqual(repo.array_hash(valid),repo.array_hash(validity_mask(op.output_representation)))
    def test_closest_integer_aspect_and_warp_distortion(self):
        self.assertEqual(int(np.floor(24*224/40+.5)),134)
        self.assertLess(abs(134/224-.6),abs(136/224-.6));self.assertAlmostEqual((224/24)/(224/40),5/3)
    def test_independent_references_random_extremes(self):
        rng=np.random.default_rng(57)
        for _ in range(12):
            x=rng.integers(0,256,(40,24),dtype=np.uint8)
            for pid,op in self.ops.items():np.testing.assert_allclose(op.transform(x),resolution_reference(x,pid),rtol=0,atol=ABSOLUTE_TOLERANCE_DN)
    def test_synthetic_seventy_five_outputs(self):
        self.assertEqual(len(fixtures()),15)
        for pid,op in self.ops.items():
            result=run_synthetic(pid,op);self.assertEqual(result['verification']['synthetic_outputs'],15);self.assertEqual(result['verification']['dataset_images_added'],0)
    def test_input_immutable_and_byte_repeatability(self):
        x=np.random.default_rng(3).integers(0,256,(40,24),dtype=np.uint8);x.setflags(write=False);before=x.tobytes()
        for op in self.ops.values():self.assertEqual(op.transform(x).tobytes(),op.transform(x).tobytes());self.assertEqual(x.tobytes(),before)
    def test_invalid_masks_channels_shapes_and_dtypes(self):
        x=np.zeros((40,24),np.uint8)
        for op in self.ops.values():
            for bad in (x.astype(bool),x.astype(np.float32),x[...,None],x[:20],np.zeros((224,224),np.uint8)):
                with self.assertRaises(ValueError):op.transform(bad)
    def test_float_helper_no_hidden_quantization(self):
        x=np.full((40,24),-.25,np.float32);y=resize_float(x,(224,224),'bilinear')
        np.testing.assert_allclose(y,-.25,rtol=0,atol=1e-7)
        for bad in (x.astype(np.float64),x.astype(bool),np.full((40,24),np.nan,np.float32)):
            with self.assertRaises(ValueError):resize_float(bad,(224,224),'bilinear')
    def test_prespecified_parameter_and_geometry_rejections(self):
        for kind in PIPELINES.values():
            for invalid in ({'clip':True},{'padding_value':120.},{'unknown':1}):
                with self.assertRaises(ValueError):kind(invalid)
        with self.assertRaises(ValueError):resize_float(np.zeros((40,24),np.float32),(80,48),'bilinear',True)
    def test_registered_fingerprints_and_memory(self):
        fingerprints=set()
        for pid,op in self.ops.items():
            fingerprints.add(op.get_fingerprint());self.assertEqual(op.get_fingerprint(),OperationRegistry().instantiate(op.operation_name).get_fingerprint())
            self.assertEqual(op.transform(np.zeros((40,24),np.uint8)).nbytes,15360 if op.shape==(80,48) else 200704)
        self.assertEqual(len(fingerprints),5)
    def test_import_order_and_phase6_lock(self):
        for phase in ['5']+[str(i) for i in range(6,14)]:
            with self.assertRaises(PhaseLockError):assert_phase_approved(phase)
        p=subprocess.run([sys.executable,'-B','-c','from DAL.Data_Preprocessing.Resolution_Transformation.resolution_service import ResolutionService; import RUN'],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)

class TestResolutionIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root,cls.path,cls.raw=_create_temp_phase52_workspace(Path(cls.tmp.name));base=ConfigurationValidator(ROOT).load_base_config()
        cls.raw['normalization']['generate_visualizations']=False
        for section in ('contrast_enhancement','noise_reduction','background_correction','candidate_regions','resolution_transformation'):
            cls.raw[section]=copy.deepcopy(base[section]);cls.raw[section]['generate_visualizations']=False
        cls.raw['resolution_transformation']['generate_visualizations']=True;cls.raw['resolution_transformation']['figure_dpi']=50
        cls.path.write_text(yaml.safe_dump(cls.raw,sort_keys=False),encoding='utf-8');cls.dal=DALCore(cls.root)
        cls.dal.run_normalization(cls.path);cls.dal.run_contrast(cls.path);cls.dal.run_noise_reduction(cls.path);cls.dal.run_background(cls.path);cls.dal.run_anomaly_regions(cls.path)
        cls.protected={p:compute_file_sha256(p) for p in (cls.root/'dataset/processed').rglob('*') if p.is_file()}
        cls.validator=ConfigurationValidator(cls.root);cls.config=cls.validator.load_resolution_config(cls.path);cls.acq=cls.validator.load_acquisition_config(cls.path)
        cls.result=cls.dal.run_resolution(cls.path)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_coverage_and_bound_references(self):
        self.assertEqual(self.result.total_image_transformations,1560);self.assertEqual(self.result.synthetic_transformations,75)
        self.assertEqual(len(self.result.generated_visualizations),3);self.assertEqual(len(self.result.pipeline_results),5)
        for r in self.result.pipeline_results:
            self.assertEqual((r.train_processed_count,r.validation_processed_count),(252,60));self.assertEqual(r.independent_verification['outputs_verified'],312)
            rows=repo.read_rows(Path(r.output_dir)/'preprocessing_manifest.csv');checks=repo.read_rows(Path(r.output_dir)/'numerical_validation.csv')
            for row,check in zip(rows,checks):
                self.assertEqual(row['output_sha256'],check['production_sha256']);self.assertEqual(row['original_sample_id'],check['original_sample_id'])
                self.assertLessEqual(float(check['maximum_absolute_error_dn']),ABSOLUTE_TOLERANCE_DN)
    def test_lazy_bounded_arrays_and_validity_metadata(self):
        for r in self.result.pipeline_results:
            self.assertFalse(r.diagnostics['full_array_collection_persisted']);self.assertEqual(r.diagnostics['maximum_transformed_batch_size'],1)
            self.assertEqual(r.diagnostics['representative_training_arrays_retained'],12)
            payload=repo._restore(repo.read_json(Path(r.output_dir)/'comparison_payload.json'))
            self.assertEqual(len(payload['visual']),12);self.assertEqual(len(payload['synthetic']['visual']),15)
            mask=validity_mask(r.output_representation);self.assertEqual(repo.array_hash(mask),payload['validity_mask_sha256'])
            self.assertFalse(list(Path(r.output_dir).glob('*.npy')))
    def test_reuse_without_decode_and_unchanged_bundles(self):
        paths=[Path(p) for r in self.result.pipeline_results for p in r.generated_artifacts];before={p:(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths}
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            result=self.dal.run_resolution(self.path);decode.assert_not_called()
        self.assertEqual(result.total_image_transformations,0);self.assertEqual(result.synthetic_transformations,0);self.assertEqual(result.reused_pipeline_count,5)
        self.assertEqual(result.comparison_fingerprint,self.result.comparison_fingerprint);self.assertEqual(before,{p:(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths})
    def test_corrupt_artifact_fails_before_decode(self):
        path=Path(self.result.pipeline_results[0].output_dir)/'preprocessing_manifest.csv';original=path.read_bytes()
        try:
            path.write_bytes(original+b'corrupt')
            with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                with self.assertRaises(RuntimeError):self.dal.run_resolution(self.path)
                decode.assert_not_called()
        finally:path.write_bytes(original)
    def test_compatible_missing_marker_repair(self):
        r=self.result.pipeline_results[0];path=Path(r.output_dir)/'artifact_checksums.json';original=path.read_bytes();path.unlink()
        try:
            result=self.dal.run_resolution(self.path,target_pipelines=[r.pipeline_id])
            self.assertEqual(result.total_image_transformations,312);self.assertEqual(result.pipeline_results[0].preprocessing_fingerprint,r.preprocessing_fingerprint)
            checks=json.loads(path.read_text());self.assertTrue(all(compute_file_sha256(path.parent/n)==sha for n,sha in checks['files'].items()))
        finally:
            if not path.exists():path.write_bytes(original)
    def test_strict_safeguards_and_ordering(self):
        original=self.path.read_bytes()
        try:
            for key,value in [('clip',True),('channels',3),('crop',True),('persist_full_arrays',True),('dataset_fitting',True),('output_batch_size',2),('rgb_replication',True),('pretrained_weights',True)]:
                raw=copy.deepcopy(self.raw);raw['resolution_transformation'][key]=value;self.path.write_text(yaml.safe_dump(raw),encoding='utf-8')
                with self.assertRaises(ConfigurationError):self.validator.load_resolution_config(self.path)
        finally:self.path.write_bytes(original)
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path));entry=registry.get('S1_nearest_80x48_v1');entry.configuration['steps'].append({'op':'hist_eq'})
        with self.assertRaises(ValueError):build_resolution(self.config,entry.pipeline_id,registry)
    def test_prior_artifacts_test_guard_and_s0_alias(self):
        self.assertEqual(self.protected,{p:compute_file_sha256(p) for p in self.protected})
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path));loader,_,_,_=verify_dependencies(self.acq,self.config,registry)
        self.assertEqual(self.config.settings['native_identity_alias'],'P0')
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            with self.assertRaises(PermissionError):list(loader.iter_partition_samples('test'))
            decode.assert_not_called()
    def test_cli_standalone_reuse(self):
        self.assertEqual(RUN.main(['--mode','preprocess-resolution','--pipeline','S5_bilinear_224pad_v1','--project-root',str(self.root),'--config',str(self.path)]),0)

if __name__=='__main__':unittest.main()
