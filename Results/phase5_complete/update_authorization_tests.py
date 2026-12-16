"""Retain previous tests while updating only the newly authorized phase boundary."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for name in ('test_phase5_1_preprocessing.py','test_phase5_2_normalization.py'):
    path=ROOT/'Tests'/name;text=path.read_text(encoding='utf-8')
    old='("4", 4, "5", "5.5", "5.6", "5.7", "5.8", "5.9", "6", "13")'
    assert old in text;text=text.replace(old,'("4", 4, "5", "6", "7", "8", "9", "10", "11", "12", "13")')
    if name=='test_phase5_1_preprocessing.py':
        text=text.replace('with self.assertRaises(PhaseLockError):\n                mod.execute_locked_placeholder()',
                          'with self.assertRaises(NotImplementedError):\n                mod.execute_locked_placeholder()')
    path.write_text(text,encoding='utf-8')
for name in ('test_phase5_3_contrast.py','test_phase5_4_noise_reduction.py'):
    path=ROOT/'Tests'/name;text=path.read_text(encoding='utf-8');old="['5']+[f'5.{i}' for i in range(5,10)]+[str(i) for i in range(6,14)]"
    assert old in text;text=text.replace(old,"['5']+[str(i) for i in range(6,14)]")
    path.write_text(text,encoding='utf-8')
path=ROOT/'Tests/test_preprocessing_and_features.py';text=path.read_text(encoding='utf-8')
text=text.replace('with self.assertRaises(PhaseLockError):\n                op_reg.instantiate(locked)',
                  'with self.assertRaises(RuntimeError):\n                op_reg.instantiate(locked)')
text=text.replace('with self.assertRaises(PhaseLockError):\n            assert_phase_approved("5.5")',
    'for phase in ("5.5", "5.6", "5.7", "5.8", "5.9"):\n            assert_phase_approved(phase)\n        for phase in range(6,14):\n            with self.assertRaises(PhaseLockError):\n                assert_phase_approved(phase)')
path.write_text(text,encoding='utf-8')
path=ROOT/'RUN.py';text=path.read_text(encoding='utf-8')
text=text.replace('Current Project State: Phases 4.1-4.9 and 5.1-5.4 Authorized','Current Project State: Phases 4.1-4.9 and 5.1-5.9 Authorized')
text=text.replace('Phases 5.4-5.9 and 6-13 remain strictly locked.','Phases 6-13 and generic complete-project execution remain locked.')
text=text.replace('Execution mode (Phases 5.4-5.9 and 6-13 remain locked).','Execution mode (Phases 6-13 remain locked).')
text=text.replace('Phases 4.1-4.9 and 5.1-5.4 authorized (P0, normalization, contrast, denoising); Phase 5 as a whole, 5.5+ and 6-13 locked.',
    'Phases 4.1-4.9 and 5.1-5.9 authorized; remaining preprocessing stages execute sequentially. Generic Phase 5 and Phases 6-13 remain locked.')
path.write_text(text,encoding='utf-8')
print('Preserved previous methods and equivalent downstream locks; authorized only requested preprocessing subphases.')
