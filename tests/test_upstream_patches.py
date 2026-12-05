"""Patch integrity and exact patched CPU control flow; no CUDA timing proof."""
import ast
import contextlib
import hashlib
import os
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from budian.config import Config
from budian.speculation import plan
from budian.upstream_patches import apply, manifest, policy


def original_source():
    root = Path(__file__).resolve().parents[1]
    spec = manifest()
    with tarfile.open(root/'upstream/archives/vllm-upstream.tar.gz') as archive:
        name = next(m.name for m in archive if m.name.endswith('/'+spec['path']))
        return archive.extractfile(name).read()


def method(text, name):
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AdaptiveVerificationManager')
    node = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
    scope={'torch':SimpleNamespace(Tensor=object,accelerator=SimpleNamespace(current_stream=lambda device:'current')),
           'gpu_sync_allowed':contextlib.nullcontext,'stream':lambda *args:contextlib.nullcontext()}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<upstream-method>','exec'),scope)
    return scope[name]


class Array(np.ndarray):
    def fill_(self,value):
        self[...]=value
        return self


def arr(value):
    return np.array(value,dtype=np.float64).view(Array)


def state(enabled, ready):
    buffers=[SimpleNamespace(np=arr(np.full((4,3),.2)),gpu=SimpleNamespace(copy_=MagicMock()),copy_to_cpu=MagicMock()) for _ in range(2)]
    return SimpleNamespace(_nonblocking_confidence_copy=enabled,_stale_idx=0,_pending_resets=[[],[]],
        _confidence_probs=arr(np.ones((4,3))),_stale_confidences=buffers,
        _copy_events=[MagicMock(query=MagicMock(return_value=ready)) for _ in range(2)],
        _copy_stream=SimpleNamespace(wait_stream=MagicMock()),req_states=SimpleNamespace(device='fixture'))


class UpstreamPatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original=original_source()
        cls.temporary=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temporary.name)
        cls.file=cls.root/manifest()['path']
        cls.file.parent.mkdir(parents=True)
        cls.file.write_bytes(cls.original)
        apply(cls.root,'apply')
        cls.updated=cls.file.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_hash_bound_apply_is_idempotent_and_exactly_reversible(self):
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/manifest()['path']
            file.parent.mkdir(parents=True)
            file.write_bytes(self.original)
            self.assertFalse(apply(directory)['changed'])
            self.assertTrue(apply(directory,'apply')['changed'])
            self.assertEqual(file.read_bytes(),self.updated)
            self.assertFalse(apply(directory,'apply')['changed'])
            self.assertTrue(apply(directory,'revert')['changed'])
            self.assertEqual(file.read_bytes(),self.original)
            self.assertFalse(apply(directory,'revert')['changed'])
            file.write_bytes(self.original+b'# unexpected change\n')
            before=file.read_bytes()
            with self.assertRaisesRegex(ValueError,'unknown upstream'):
                apply(directory,'apply')
            self.assertEqual(file.read_bytes(),before)

    def test_target_verifier_and_cost_math_are_unchanged(self):
        before,after=ast.parse(self.original),ast.parse(self.updated)
        def definitions(tree):
            result={}
            for node in tree.body:
                if isinstance(node,ast.FunctionDef):result[node.name]=ast.dump(node)
                if isinstance(node,ast.ClassDef):
                    for n in node.body:
                        if isinstance(n,ast.FunctionDef) and n.name not in {'__init__','record_confidences'}:
                            result[node.name+'.'+n.name]=ast.dump(n)
            return result
        self.assertEqual(definitions(before),definitions(after))
        self.assertEqual(hashlib.sha256(self.updated).hexdigest(),manifest()['patched_sha256'])

    def test_unfinished_copy_keeps_pending_resets_and_refreshes_gpu_confidence(self):
        add=method(self.updated,'add_request')
        record=method(self.updated,'record_confidences')
        manager=state(True,False)
        add(manager,2)
        self.assertEqual(manager._pending_resets,[[],[2]])
        batch=SimpleNamespace(num_reqs=1,idx_mapping=np.array([2]))
        record(manager,np.full((1,3),.9),batch)
        self.assertEqual(manager._stale_idx,0)
        self.assertEqual(manager._pending_resets,[[],[2]])
        np.testing.assert_array_equal(manager._confidence_probs[2],np.full(3,.9))
        np.testing.assert_array_equal(manager._stale_confidences[1].np[2],np.full(3,.2))
        for event in manager._copy_events:event.synchronize.assert_not_called()
        for buffer in manager._stale_confidences:buffer.copy_to_cpu.assert_not_called()
        manager._copy_events[1].query.return_value=True
        record(manager,np.full((1,3),.8),batch)
        self.assertEqual(manager._stale_idx,1)
        self.assertEqual(manager._pending_resets,[[],[]])
        np.testing.assert_array_equal(manager._stale_confidences[1].np[2],np.ones(3))
        manager._stale_confidences[0].copy_to_cpu.assert_called_once()
        manager._copy_events[0].record.assert_called_once()

    def test_disabled_control_flow_matches_original_and_never_queries(self):
        a,b=state(False,False),state(False,False)
        a._pending_resets[1]=[2]
        b._pending_resets[1]=[2]
        batch=SimpleNamespace(num_reqs=1,idx_mapping=np.array([2]))
        confidence=np.full((1,3),.7)
        method(self.original,'record_confidences')(a,confidence,batch)
        method(self.updated,'record_confidences')(b,confidence,batch)
        self.assertEqual(a._stale_idx,b._stale_idx)
        self.assertEqual(a._pending_resets,b._pending_resets)
        np.testing.assert_array_equal(a._confidence_probs,b._confidence_probs)
        b._copy_events[1].synchronize.assert_called_once()
        b._copy_events[1].query.assert_not_called()
        for i in range(2):np.testing.assert_array_equal(a._stale_confidences[i].np,b._stale_confidences[i].np)

    def test_non_target_devices_and_unpatched_installations_cannot_opt_in(self):
        config=Config(mtp_enabled=True,mtp_nonblocking_confidence_copy=True)
        self.assertEqual(plan(config, {})['environment']['ORYN_MTP_NONBLOCKING_D2H'],'1')
        for cap in ('8.9','10.0','12.1'):
            with patch('budian.upstream_patches.installed_support',return_value=True):
                result=policy(config,{'gpus':[{'index':0,'compute_capability':cap}]})
            self.assertTrue(result['problems'])
        target={'gpus':[{'index':0,'compute_capability':'12.0'}]}
        with patch('budian.upstream_patches.installed_support',return_value=False):
            self.assertTrue(policy(config,target)['problems'])
        with patch('budian.upstream_patches.installed_support',return_value=True):
            self.assertTrue(policy(config,target)['enabled'])
        with patch('budian.upstream_patches.installed_support',side_effect=AssertionError('must not inspect default')):
            self.assertFalse(policy(Config(),{})['enabled'])

    def test_upstream_gate_requires_both_explicit_environment_and_sm120(self):
        tree=ast.parse(self.updated)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AdaptiveVerificationManager')
        init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        value=next(n.value for n in init.body if isinstance(n,ast.Assign) and
                   any(isinstance(t,ast.Attribute) and t.attr=='_nonblocking_confidence_copy' for t in n.targets))
        expression=compile(ast.Expression(value),'<upstream-gate>','eval')
        for flag,cap,expected in [('0',(12,0),False),('1',(12,0),True),('1',(8,9),False),('1',(10,0),False)]:
            with patch.dict(os.environ,{'ORYN_MTP_NONBLOCKING_D2H':flag}):
                self.assertEqual(eval(expression,{'os':os,'device':'fixture',
                    'torch':SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda device:cap))}),expected)
