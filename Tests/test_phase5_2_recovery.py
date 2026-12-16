"""Recovery regressions: independent formulas, provenance rejection and import isolation.

Float32 formula tolerance: rtol=0, atol=1e-6. Float64 fitted-statistic
tolerance: absolute 1e-10. Deterministic arrays and hashes must match exactly.
"""
from dataclasses import replace
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from Configuration.schema_validator import ConfigurationValidator, ConfigurationError
from Contracts.feature_contracts import FitScopeToken
from DAL.Data_Preprocessing.Normalization.fixed_range_scaling import FixedRangeScalingOperation
from DAL.Data_Preprocessing.Normalization.per_image_minmax import PerImageMinMaxOperation
from DAL.Data_Preprocessing.Normalization.per_image_zscore import PerImageZScoreOperation
from DAL.Data_Preprocessing.Normalization.global_zscore import GlobalZScoreOperation
from DAL.Data_Preprocessing.Normalization.global_robust_scaling import GlobalRobustScalingOperation
from DAL.Data_Preprocessing.Normalization.global_percentile_normalization import GlobalPercentileNormalizationOperation
from DAL.Data_Preprocessing.Normalization.per_image_percentile_normalization import PerImagePercentileNormalizationOperation
from DAL.Data_Preprocessing.Normalization.normalization_statistics import compute_histogram_256, histogram_quantile
from DAL.Data_Preprocessing.Normalization.normalization_service import NormalizationService
from DAL.Data_Preprocessing.Normalization.normalization_integrity import verify_normalization_sources
from DAL.Data_Preprocessing.Pipeline_Management.operation_registry import PipelineRegistry
from DAL.Data_Preprocessing.Pipeline_Management.fit_scope_guard import FitScopeGuard
from DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader import PartitionAwareLoader
from Tests.test_phase5_2_normalization import _create_temp_phase52_workspace


CLASSES = (FixedRangeScalingOperation, PerImageMinMaxOperation, PerImageZScoreOperation,
           GlobalZScoreOperation, GlobalRobustScalingOperation, GlobalPercentileNormalizationOperation,
           PerImagePercentileNormalizationOperation)


class TestNormalizationRecoveryMath(unittest.TestCase):
    def test_all_formulas_extremes_near_constants_and_immutability(self):
        ramp = (np.arange(960) % 256).astype(np.uint8).reshape(40, 24)
        near = np.full((40,24), 254, np.uint8); near[0,0] = 255
        fixtures = [ramp, near] + [np.full((40,24),v,np.uint8) for v in (0,137,255)]
        train = np.stack([ramp, 255-ramp])
        token = FitScopeToken('outer_train_only','f'*64,2,None,True,True,False)
        ftrain = train.astype(np.float64)
        for arr in fixtures:
            original = arr.copy(); x = arr.astype(np.float64)
            for i, cls in enumerate(CLASSES):
                with self.subTest(fixture=int(arr[0,0]), algorithm=cls.__name__):
                    op = cls()
                    if op.requires_fitting:
                        op.fit(train,token)
                    if i == 0: expected = x / 255
                    elif i == 1: expected = (x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
                    elif i == 2: expected = (x-x.mean())/x.std() if x.std() else np.zeros_like(x)
                    elif i == 3: expected = (x-ftrain.mean())/ftrain.std()
                    elif i == 4:
                        q25,med,q75 = np.percentile(ftrain,[25,50,75],method='linear')
                        expected = (x-med)/(q75-q25)
                    else:
                        lo,hi = np.percentile(ftrain if i==5 else x,[2,98],method='linear')
                        expected = (np.clip(x,lo,hi)-lo)/(hi-lo) if hi>lo else np.zeros_like(x)
                    result = op.transform(arr)
                    np.testing.assert_allclose(result,expected,rtol=0,atol=1e-6)
                    np.testing.assert_array_equal(result,op.transform(arr))
                    np.testing.assert_array_equal(arr,original)
                    self.assertEqual(result.shape,(40,24)); self.assertEqual(result.dtype,np.float32)
                    self.assertTrue(np.isfinite(result).all())

    def test_stateful_zero_denominators_and_unauthorized_fit_inputs(self):
        batch=np.full((2,40,24),137,np.uint8)
        token=FitScopeToken('outer_train_only','f'*64,2,None,True,True,False)
        for cls in CLASSES[3:6]:
            op=cls().fit(batch,token)
            np.testing.assert_array_equal(op.transform(batch[0]),np.zeros((40,24),np.float32))
            for invalid in (batch.astype(np.float32),batch.astype(np.uint16),batch[:1]):
                with self.assertRaises(ValueError): cls().fit(invalid,token)
            with self.assertRaises(PermissionError): cls().fit(batch,replace(token,outer_validation_excluded=False))
            with self.assertRaises(PermissionError): cls().fit(batch,None)

    def test_histogram_interpolation_all_supported_methods_and_rank_ties(self):
        # Includes even/odd virtual ranks at exact half steps (NumPy nearest uses ties-to-even).
        for data in ([0,10,20,30], [0,0,255], [1], [0,255]):
            x=np.asarray(data,np.uint8); hist=compute_histogram_256(x)
            for method in ('linear','lower','higher','midpoint','nearest'):
                for q in (0,2,25,50,75,98,100):
                    self.assertAlmostEqual(histogram_quantile(hist,q,method),float(np.percentile(x,q,method=method)),places=10)

    def test_population_std_and_nonfinite_parameters_rejected(self):
        for cls in CLASSES[1:]:
            for eps in (0,-1,float('nan'),float('inf')):
                with self.assertRaises(ValueError): cls({'eps':eps})
        for cls in (PerImageZScoreOperation,GlobalZScoreOperation):
            with self.assertRaises(ValueError): cls({'ddof':1})
        with self.assertRaises(ValueError): FixedRangeScalingOperation({'divisor':128})

    def test_fresh_process_imports_preserve_cli_and_package_exports(self):
        scripts = ['import RUN; assert RUN.main(["--mode","status"]) == 0',
                   'from DAL.Data_Preprocessing.Normalization.fixed_range_scaling import FixedRangeScalingOperation',
                   'from DAL.Data_Preprocessing.Pipeline_Management import OperationRegistry, build_authorized_pipeline']
        for script in scripts:
            result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_all_fold_leakage_boundaries(self):
        train={f't{i}' for i in range(10)}
        vals={i:{f't{2*(i-1)}',f't{2*(i-1)+1}'} for i in range(1,6)}
        folds={i:train-vals[i] for i in vals}
        guard=FitScopeGuard(train,{'outer-val'},{'test'},folds,vals)
        outer=guard.authorize_outer_train_fit(train)
        for fid in folds:
            for forbidden in (vals[fid],{'outer-val'},{'test'}):
                with self.assertRaises(PermissionError): guard.authorize_cv_fold_fit(fid,folds[fid]|forbidden)
            with self.assertRaises(PermissionError): guard.assert_token_valid_for_cv_fold(outer,fid)


class TestNormalizationRecoveryIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root,cls.cfg_path,cls.raw_cfg=_create_temp_phase52_workspace(Path(cls.tmp.name))
        validator=ConfigurationValidator(cls.root)
        cls.cfg=validator.load_normalization_config(cls.cfg_path)
        cls.acq=validator.load_acquisition_config(cls.cfg_path)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_changed_cv_membership_and_label_metadata_fail_before_decode(self):
        targets=[Path(self.cfg.source_cv_dir)/'fold_01/fold_train_manifest.csv',
                 Path(self.cfg.source_split_dir)/'train_manifest.csv']
        for path in targets:
            original=path.read_bytes()
            try:
                text=original.decode(); lines=text.splitlines(); row=lines[1].split(',')
                row[0]='ISM_UNKNOWN'; lines[1]=','.join(row); path.write_text('\n'.join(lines),encoding='utf-8')
                with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
                    with self.assertRaises((RuntimeError,KeyError)):
                        verify_normalization_sources(self.acq,self.cfg,PipelineRegistry(Path(self.cfg.pipelines_config_path)))
                    decode.assert_not_called()
            finally: path.write_bytes(original)

    def test_test_partition_loader_blocks_before_decode(self):
        loader=PartitionAwareLoader(self.acq,NormalizationService._to_loader_proxy(self.cfg))
        with patch('DAL.Data_Preprocessing.Pipeline_Management.partition_aware_loader.load_native_image') as decode:
            with self.assertRaises(PermissionError): list(loader.iter_partition_samples('test'))
            decode.assert_not_called()

    def test_pipeline_parameters_are_independent_and_chains_rejected(self):
        path=Path(self.cfg.pipelines_config_path); original=path.read_bytes()
        try:
            obj=yaml.safe_load(original)
            obj['pipelines']['N7_image_percentile']['steps'][0]['p_low']=5.0
            path.write_text(yaml.safe_dump(obj),encoding='utf-8')
            op,_,_,_=NormalizationService()._build_operation('N7_image_percentile',self.cfg)
            self.assertEqual(op.p_low,5.0)
            other,_,_,_=NormalizationService()._build_operation('N6_global_percentile',self.cfg)
            self.assertEqual(other.p_low,2.0)
            obj['pipelines']['N7_image_percentile']['steps'].append(obj['pipelines']['N1_fixed_scale']['steps'][0])
            path.write_text(yaml.safe_dump(obj),encoding='utf-8')
            with self.assertRaises(ValueError): NormalizationService()._build_operation('N7_image_percentile',self.cfg)
        finally: path.write_bytes(original)
