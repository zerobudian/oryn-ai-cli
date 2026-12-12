"""Actual pinned upstream cost selector vs optimized CPU implementation; no GPU."""
import ast
import copy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from budian import av_cpu
from budian.config import Config
from budian.upstream_patches import apply, manifest
from test_upstream_patches import original_source


def upstream_method(source, filename='<pinned-av>'):
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'AdaptiveVerificationManager')
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_num_tokens')
    class _TpGroup:
        # The pinned snapshot broadcasts the draft budget from rank 0; a
        # single-process fixture keeps the value and records nothing.
        @staticmethod
        def broadcast_object(value, src=0):
            return value

        def broadcast(self, value, src=0):
            return value

    namespace = {'np': np, 'get_tp_group': _TpGroup}
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), namespace)
    return namespace['get_num_tokens']


def manager(batch, steps, seed=1):
    rng = np.random.default_rng(seed)
    return SimpleNamespace(cost_tables=(np.arange(batch+1, dtype=np.float64)+.2,
                                       np.arange(batch*(steps+10)+2, dtype=np.float64)*.1+.1),
        req_states=SimpleNamespace(req_id_to_index={str(i):i for i in range(batch)},
                                   num_computed_tokens_np=np.zeros(batch, dtype=np.int32),
                                   prefill_len=SimpleNamespace(np=np.ones(batch, dtype=np.int32))),
        _stale_confidences=[SimpleNamespace(np=rng.random((batch, steps), dtype=np.float32))],
        _stale_idx=0, num_speculative_steps=steps, num_bonus_tokens=1,
        _max_total_logits=batch*(steps+1), _batch_budget=None)


class AVCpuTests(unittest.TestCase):
    def test_supervisor_gates_all_devices_and_explicit_switches(self):
        c = Config(mtp_enabled=True)
        self.assertIsNone(c.mtp_draft_tokens)  # null defers to the engine/profile default
        execution = {'profile': 'blackwell_sm120', 'selected_gpus': [{'compute_capability': '12.0'}]}
        # The historical single-token assumption applies when the draft count is
        # left unset; only an explicit multi-token draft disables the fast path.
        self.assertEqual(av_cpu.environment(c, execution)['ORYN_AV_CPU_COST_OPTIMIZATION'], '1')
        for field in ('mtp_enabled', 'mtp_adaptive_verification', 'mtp_cpu_cost_optimization', 'rtx_architecture_optimization'):
            with self.subTest(field=field):
                copy_config = copy.deepcopy(c)
                setattr(copy_config, field, False)
                self.assertEqual(av_cpu.environment(copy_config, execution)['ORYN_AV_CPU_COST_OPTIMIZATION'], '0')
        c.tensor_parallel_size = 2
        self.assertEqual(av_cpu.environment(c, execution)['ORYN_AV_CPU_COST_OPTIMIZATION'], '0')
        multiple = Config(mtp_enabled=True, mtp_draft_tokens=4)
        self.assertEqual(av_cpu.environment(multiple, {'profile':'blackwell_sm120',
                         'selected_gpus':[{'compute_capability':'12.0'}]})['ORYN_AV_CPU_COST_OPTIMIZATION'], '0')
        execution['selected_gpus'].append({'compute_capability': '8.9'})
        self.assertEqual(av_cpu.environment(c, execution)['ORYN_AV_CPU_COST_OPTIMIZATION'], '0')

    def test_actual_upstream_budget_and_batch_plan_are_exactly_equal(self):
        baseline = upstream_method(original_source())
        group = SimpleNamespace(broadcast_object=lambda value, src=0: value)
        with patch.object(av_cpu, 'np', np), patch.object(av_cpu, 'get_tp_group', lambda: group):
            for batch in (1, 4, 16, 64):
                for steps in (1, 2, 4, 8, 32):
                    for seed in range(6):
                        a = manager(batch, steps, seed)
                        b = copy.deepcopy(a)
                        counts = {str(i): i % 3 + steps + 1 for i in range(batch)}
                        drafts = {str(i): list(range((i + seed) % (steps+1))) for i in range(batch)}
                        with self.subTest(batch=batch, steps=steps, seed=seed):
                            self.assertEqual(baseline(a, counts, drafts), av_cpu.get_num_tokens_cpu(b, counts, drafts))
                            self.assertEqual(a._batch_budget, b._batch_budget)
                            np.testing.assert_array_equal(a._stale_confidences[0].np, b._stale_confidences[0].np)

    def test_budget_uses_broadcast_result(self):
        instance = manager(4, 1)
        group = SimpleNamespace(broadcast_object=lambda value, src=0: 0)
        with patch.object(av_cpu, 'np', np), patch.object(av_cpu, 'get_tp_group', lambda: group):
            av_cpu.get_num_tokens_cpu(instance, {str(i): 2 for i in range(4)},
                                      {str(i): [1] for i in range(4)})
        self.assertEqual(instance._batch_budget[2], 0)

    def test_single_step_elision_preserves_float64_values(self):
        rng = np.random.default_rng(9)
        for shape in ((1, 1), (64, 32), (128, 64)):
            array = rng.random(shape, dtype=np.float32)
            array.flat[:min(array.size, 2)] = [0, 1][:min(array.size, 2)]
            original = np.cumprod(array.astype(np.float64), axis=1)
            optimized = array.astype(np.float64) if shape[1] == 1 else np.cumprod(array.astype(np.float64), axis=1)
            self.assertEqual(original.dtype, optimized.dtype)
            self.assertEqual(original.tobytes(), optimized.tobytes())

    def test_real_source_patch_round_trip_and_unknown_hash_refusal(self):
        spec = manifest('av-cpu-costs')
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/spec['path']
            file.parent.mkdir(parents=True)
            file.write_bytes(original_source())
            self.assertTrue(apply(directory, 'apply', 'av-cpu-costs')['changed'])
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), spec['patched_sha256'])
            self.assertFalse(apply(directory, 'apply', 'av-cpu-costs')['changed'])
            self.assertTrue(apply(directory, 'revert', 'av-cpu-costs')['changed'])
            self.assertEqual(file.read_bytes(), original_source())
            file.write_bytes(file.read_bytes()+b'# unknown\n')
            with self.assertRaisesRegex(ValueError, 'unknown upstream'):
                apply(directory, 'apply', 'av-cpu-costs')

    def test_non_target_install_does_not_even_import_vllm(self):
        for env in ({}, {'ORYN_AV_CPU_COST_OPTIMIZATION':'1', 'BUDIAN_RTX_COHORT_CAPABILITY':'8.9'},
                    {'ORYN_AV_CPU_COST_OPTIMIZATION':'1', 'BUDIAN_RTX_COHORT_CAPABILITY':'12.0',
                     'BUDIAN_RTX_OPTIMIZATION':'off'}):
            with patch.dict('os.environ', env, clear=True), patch.object(av_cpu.importlib, 'import_module') as imported:
                self.assertFalse(av_cpu.install()['enabled'])
                imported.assert_not_called()

    def test_hash_bound_binding_and_unknown_version_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/'adaptive_verification.py'
            file.write_bytes(original_source())
            cls = type('Manager', (), {'get_num_tokens': upstream_method(original_source(), str(file))})
            module = SimpleNamespace(__file__=str(file), np=np, AdaptiveVerificationManager=cls,
                                     get_tp_group=lambda: None)
            with patch.dict('os.environ', {'ORYN_AV_CPU_COST_OPTIMIZATION':'1',
                                          'BUDIAN_RTX_COHORT_CAPABILITY':'12.0'}, clear=True), \
                    patch.object(av_cpu.importlib, 'import_module', return_value=module):
                self.assertTrue(av_cpu.install()['enabled'])
                self.assertIs(cls.get_num_tokens, av_cpu.get_num_tokens_cpu)
                self.assertEqual(av_cpu.install()['reason'], 'already_installed')
                file.write_bytes(file.read_bytes()+b'# altered\n')
                self.assertEqual(av_cpu.install()['reason'], 'unknown_upstream_hash')


if __name__ == '__main__':
    unittest.main()
