"""Threshold, connectivity, representation and artifact safeguards for unverified candidates."""
from pathlib import Path
import copy,json,subprocess,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import yaml
import RUN
from Configuration.schema_validator import ConfigurationValidator,ConfigurationError
from DAL.dal_core import DALCore
from DAL.Data_Preprocessing.Anomaly_Region_Extraction.candidate_operations import PIPELINES,otsu_threshold
from DAL.Data_Preprocessing.Anomaly_Region_Extraction.candidate_configuration import build_candidate,verify_dependencies,identity
from DAL.Data_Preprocessing.Anomaly_Region_Extraction.components import connected_components,component_records,pack_mask,unpack_mask
from DAL.Data_Preprocessing.Anomaly_Region_Extraction.synthetic_validation import fixtures,run_synthetic
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import OperationRegistry,PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management import representation_artifact_repository as repo
from Utilities.candidate_reference import candidate_reference,percentile_sorted,otsu_reference,flood_fill_reference,component_reference
from Utilities.hashing import compute_file_sha256
from Utilities.phase_guard import assert_phase_approved,PhaseLockError
from Tests.test_phase5_2_normalization import _create_temp_phase52_workspace

ROOT=Path(__file__).resolve().parents[1]

class TestCandidateMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.ops={pid:kind() for pid,kind in PIPELINES.items()}
    def test_seven_masks_six_requested_methods(self):
        self.assertEqual(len(self.ops),7)
        for op in self.ops.values():
            self.assertEqual(op.authorized_phase,'5.6');self.assertEqual(op.output_representation['representation_type'],'candidate_mask')
            self.assertEqual(op.output_representation['dtype'],'bool');self.assertFalse(op.output_representation['ground_truth']);self.assertFalse(op.requires_fitting)
    def test_constants_empty(self):
        for value in (0,1,120,254,255):
            for op in self.ops.values():self.assertFalse(op.transform(np.full((40,24),value,np.uint8)).any())
    def test_percentile_linear_independent(self):
        x=np.arange(960,dtype=np.uint16).reshape(40,24).astype(np.uint8)
        for q in (5,95):self.assertEqual(percentile_sorted(x,q),float(np.percentile(x,q,method='linear')))
    def test_percentile_strict_ties_not_forced(self):
        for pid,value in [('R1_bright_p95_v1',180),('R2_dark_p5_v1',60)]:
            x=np.full((40,24),120,np.uint8);x[:10]=value
            self.assertFalse(self.ops[pid].transform(x).any())
            x=np.full((40,24),120,np.uint8);x[20,12]=value
            self.assertEqual(int(self.ops[pid].transform(x).sum()),1)
    def test_local_relative_deviation_strict_boundary(self):
        for pid,sign in [('R3_positive_local_median9_v1',1),('R4_negative_local_median9_v1',-1)]:
            x=np.full((40,24),120,np.uint8);x[20,12]=120+sign*12
            self.assertFalse(self.ops[pid].transform(x)[20,12]);x[20,12]=120+sign*13
            self.assertTrue(self.ops[pid].transform(x)[20,12])
    def test_local_floor_handles_zero_background(self):
        x=np.zeros((40,24),np.uint8);op=self.ops['R3_positive_local_median9_v1']
        x[20,12]=3;self.assertFalse(op.transform(x)[20,12]);x[20,12]=4;self.assertTrue(op.transform(x)[20,12])
    def test_morphology_strict_boundary_and_polarity(self):
        for pid,sign in [('R6B_white_tophat_candidates_v1',1),('R6D_black_tophat_candidates_v1',-1)]:
            x=np.full((40,24),120,np.uint8);x[20,12]=120+sign*3
            self.assertFalse(self.ops[pid].transform(x).any());x[20,12]=120+sign*4
            self.assertTrue(self.ops[pid].transform(x)[20,12])
    def test_otsu_exact_tie_smallest(self):
        x=np.tile(np.array([0,100,200],np.uint8),(40,8))
        self.assertEqual(otsu_threshold(x),0);self.assertEqual(otsu_reference(x),0)
        np.testing.assert_array_equal(self.ops['R5_otsu_high_partition_v1'].transform(x),x>0)
    def test_all_independent_masks_random_and_synthetic(self):
        rng=np.random.default_rng(56);arrays=[rng.integers(0,256,(40,24),dtype=np.uint8) for _ in range(8)]+[v['input'] for v in fixtures().values()]
        for x in arrays:
            for pid,op in self.ops.items():np.testing.assert_array_equal(op.transform(x),candidate_reference(x,pid))
    def test_connectivity_diagonal_and_raster_ids(self):
        mask=np.zeros((40,24),bool);mask[0,0]=mask[1,1]=mask[30,20]=True
        four,n4=connected_components(mask,4);eight,n8=connected_components(mask,8)
        self.assertEqual((n4,n8),(3,2));self.assertEqual(four[0,0],1);self.assertEqual(four[1,1],2);self.assertEqual(eight[30,20],2)
    def test_component_references_random_dense_sparse(self):
        rng=np.random.default_rng(560)
        for probability in (0.,.01,.15,.5,1.):
            mask=rng.random((40,24))<probability
            for connectivity in (4,8):
                production,count=connected_components(mask,connectivity);reference,n=flood_fill_reference(mask,connectivity);fast,nfast=component_reference(mask,connectivity)
                self.assertEqual(count,n);self.assertEqual(n,nfast);np.testing.assert_array_equal(production,reference);np.testing.assert_array_equal(fast,reference)
    def test_all_tiny_components_retained(self):
        yy,xx=np.indices((40,24));mask=(yy+xx)%2==0
        self.assertEqual(connected_components(mask,4)[1],480);self.assertEqual(connected_components(mask,8)[1],1)
        records=component_records(mask,4);self.assertEqual(len(records),480);self.assertTrue(all(r['pixel_count']==1 for r in records))
    def test_component_administrative_extent_and_mask(self):
        mask=np.zeros((40,24),bool);mask[3:5,7:9]=True;record=component_records(mask,8)[0]
        self.assertEqual(record['bbox_y0_x0_y1_x1'],[3,7,5,9]);self.assertEqual(record['pixel_count'],4);np.testing.assert_array_equal(record['mask'],mask)
    def test_lossless_packed_masks(self):
        mask=np.random.default_rng(3).random((40,24))>.7;reference=pack_mask(mask)
        self.assertEqual(len(reference),240);np.testing.assert_array_equal(unpack_mask(reference),mask)
        with self.assertRaises(ValueError):unpack_mask(reference[:-2])
    def test_reject_masks_as_intensity_and_bad_shapes(self):
        x=np.zeros((40,24),np.uint8)
        for op in self.ops.values():
            for invalid in (x.astype(float),x[:24],x[...,None],x.astype(bool)):
                with self.assertRaises(ValueError):op.transform(invalid)
        with self.assertRaises(ValueError):OperationRegistry().instantiate('hist_eq').transform(x.astype(bool))
        for invalid in (0,6,True):
            with self.assertRaises(ValueError):connected_components(x.astype(bool),invalid)
    def test_immutable_repeatable_and_no_dataset_fit(self):
        x=np.random.default_rng(4).integers(0,256,(40,24),dtype=np.uint8);x.setflags(write=False);before=x.tobytes()
        for op in self.ops.values():
            self.assertEqual(op.transform(x).tobytes(),op.transform(x).tobytes());self.assertEqual(before,x.tobytes());self.assertEqual(op.fit_scope,'stateless')
    def test_parameters_fingerprints_and_registered_metadata(self):
        fingerprints=set()
        for pid,kind in PIPELINES.items():
            op=kind();fingerprints.add(op.get_fingerprint());self.assertEqual(op.get_fingerprint(),kind().get_fingerprint())
            with self.assertRaises(ValueError):kind({'unknown':1})
        self.assertEqual(len(fingerprints),7)
        for pid,op in self.ops.items():self.assertEqual(OperationRegistry().instantiate(op.operation_name).get_fingerprint(),op.get_fingerprint())
    def test_synthetic_outputs_isolated_and_no_real_metrics(self):
        self.assertEqual(len(fixtures()),19)
        for pid,op in self.ops.items():
            result=run_synthetic(pid,op);self.assertEqual(result['verification']['synthetic_outputs'],19)
            self.assertEqual(result['verification']['dataset_images_added'],0);self.assertEqual(result['verification']['real_localization_metrics'],0)
    def test_native_geometry_and_polarity_complements_not_assumed(self):
        x=np.full((40,24),120,np.uint8);x[3,3]=180;x[30,20]=60
        bright=self.ops['R1_bright_p95_v1'].transform(x);dark=self.ops['R2_dark_p5_v1'].transform(x)
        self.assertEqual(bright.shape,(40,24));self.assertFalse(np.logical_and(bright,dark).any());self.assertLess((bright|dark).sum(),960)
    def test_later_phase_locks_and_import_order(self):
        for phase in ['5']+[str(i) for i in range(6,14)]:
            with self.assertRaises(PhaseLockError):assert_phase_approved(phase)
        proc=subprocess.run([sys.executable,'-B','-c','from DAL.Data_Preprocessing.Anomaly_Region_Extraction.candidate_service import CandidateService; import RUN'],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)

class TestCandidateIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root,cls.path,cls.raw=_create_temp_phase52_workspace(Path(cls.tmp.name));base=ConfigurationValidator(ROOT).load_base_config()
        cls.raw['normalization']['generate_visualizations']=False
        for section in ('contrast_enhancement','noise_reduction','background_correction','candidate_regions'):
            cls.raw[section]=copy.deepcopy(base[section]);cls.raw[section]['generate_visualizations']=False
        cls.raw['candidate_regions']['generate_visualizations']=True;cls.raw['candidate_regions']['figure_dpi']=50
        cls.path.write_text(yaml.safe_dump(cls.raw,sort_keys=False),encoding='utf-8');cls.dal=DALCore(cls.root)
        cls.dal.run_normalization(cls.path);cls.dal.run_contrast(cls.path);cls.dal.run_noise_reduction(cls.path);cls.dal.run_background(cls.path)
        cls.protected={p:compute_file_sha256(p) for p in (cls.root/'dataset/processed').rglob('*') if p.is_file()}
        cls.validator=ConfigurationValidator(cls.root);cls.config=cls.validator.load_candidate_config(cls.path);cls.acq=cls.validator.load_acquisition_config(cls.path)
        cls.result=cls.dal.run_anomaly_regions(cls.path)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_coverage_representations_and_every_reference(self):
        self.assertEqual(self.result.total_image_transformations,2184);self.assertEqual(self.result.synthetic_transformations,133)
        self.assertEqual(len(self.result.generated_visualizations),4);self.assertEqual(len(self.result.pipeline_results),7)
        for result in self.result.pipeline_results:
            self.assertEqual(result.train_processed_count,252);self.assertEqual(result.validation_processed_count,60)
            self.assertEqual(result.independent_verification['exact_reference_hashes'],312);self.assertEqual(result.independent_verification['exact_component_references'],624)
            self.assertEqual(result.output_representation['dtype'],'bool');self.assertEqual(result.invalid_outputs_count,0)
            rows=repo.read_rows(Path(result.output_dir)/'preprocessing_manifest.csv');self.assertEqual(len(rows),312)
            for row in rows:self.assertEqual(repo.array_hash(unpack_mask(row['packed_mask_hex'])),row['output_sha256'])
    def test_reuse_without_decode_and_immutable_bundles(self):
        paths=[Path(p) for r in self.result.pipeline_results for p in r.generated_artifacts];before={p:(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths}
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            result=self.dal.run_anomaly_regions(self.path);decode.assert_not_called()
        self.assertEqual(result.total_image_transformations,0);self.assertEqual(result.synthetic_transformations,0);self.assertEqual(result.reused_pipeline_count,7)
        self.assertEqual(result.comparison_fingerprint,self.result.comparison_fingerprint);self.assertEqual(before,{p:(compute_file_sha256(p),p.stat().st_mtime_ns) for p in paths})
    def test_corruption_rejected_before_decode(self):
        p=Path(self.result.pipeline_results[0].output_dir)/'preprocessing_manifest.csv';original=p.read_bytes()
        try:
            p.write_bytes(original+b'corrupt')
            with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                with self.assertRaises(RuntimeError):self.dal.run_anomaly_regions(self.path)
                decode.assert_not_called()
        finally:p.write_bytes(original)
    def test_missing_completion_marker_repair(self):
        r=self.result.pipeline_results[0];p=Path(r.output_dir)/'artifact_checksums.json';original=p.read_bytes();p.unlink()
        try:
            result=self.dal.run_anomaly_regions(self.path,target_pipelines=[r.pipeline_id])
            self.assertEqual(result.total_image_transformations,312);self.assertEqual(result.pipeline_results[0].preprocessing_fingerprint,r.preprocessing_fingerprint)
            checks=json.loads(p.read_text());self.assertTrue(all(compute_file_sha256(p.parent/n)==sha for n,sha in checks['files'].items()))
        finally:
            if not p.exists():p.write_bytes(original)
    def test_configuration_and_ordering_rejected(self):
        original=self.path.read_bytes()
        try:
            for key,value in [('crop',True),('top_k',1),('minimum_component_size',2),('model_annotations',True),('dataset_fitting',True),('augmentation',True),('feature_extraction',True),('model_training',True),('allow_incompatible_overwrite',True)]:
                raw=copy.deepcopy(self.raw);raw['candidate_regions'][key]=value;self.path.write_text(yaml.safe_dump(raw),encoding='utf-8')
                with self.assertRaises(ConfigurationError):self.validator.load_candidate_config(self.path)
        finally:self.path.write_bytes(original)
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path));entry=registry.get('R1_bright_p95_v1')
        entry.configuration['steps'].append({'op':'hist_eq'})
        with self.assertRaises(ValueError):build_candidate(self.config,entry.pipeline_id,registry)
    def test_prior_bundles_labels_and_test_access_protected(self):
        self.assertEqual(self.protected,{p:compute_file_sha256(p) for p in self.protected})
        registry=PipelineRegistry(Path(self.config.source.pipelines_config_path));loader,_,_,_=verify_dependencies(self.acq,self.config,registry)
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            with self.assertRaises(PermissionError):list(loader.iter_partition_samples('test'))
            decode.assert_not_called()
    def test_cli_standalone_reuse(self):
        self.assertEqual(RUN.main(['--mode','preprocess-anomaly-regions','--pipeline','R5_otsu_high_partition_v1','--project-root',str(self.root),'--config',str(self.path)]),0)

if __name__=='__main__':unittest.main()
