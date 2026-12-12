import ast
import tempfile
import types
import unittest
from pathlib import Path

from budian.upstream_patches import apply, manifest


class SchedulerOwnershipPatchTests(unittest.TestCase):
    def test_pinned_scheduler_patch_round_trip_and_nonintrusive_hook(self):
        spec = manifest('session-kv-ownership-events')
        import os
        source_root = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/workspace/vllm-current'))
        source = source_root / spec['path']
        if not source.is_file() and 'VLLM_NEW_SNAPSHOT' not in os.environ:
            self.skipTest('pinned vLLM source snapshot is unavailable')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / spec['path']
            target.parent.mkdir(parents=True)
            target.write_bytes(source.read_bytes())
            self.assertEqual(apply(root, 'apply', 'session-kv-ownership-events')['state'], 'patched')
            tree = ast.parse(target.read_text())
            scheduler = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                             and node.name == 'Scheduler')
            schedule = next(node for node in scheduler.body if isinstance(node, ast.FunctionDef)
                            and node.name == 'schedule')
            calls = [node for node in ast.walk(schedule) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == '_oryn_ownership_event']
            self.assertEqual([node.args[1].value for node in calls].count('allocated'), 2)
            preempt = next(node for node in scheduler.body if isinstance(node, ast.FunctionDef)
                           and node.name == '_preempt_request')
            calls = [node for node in ast.walk(preempt) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute)]
            event = next(node for node in calls if node.func.attr == '_oryn_ownership_event')
            free = next(node for node in calls if node.func.attr == '_free_request_blocks')
            self.assertEqual(event.args[1].value, 'preempted')
            self.assertLess(event.lineno, free.lineno)
            method = next(node for node in scheduler.body if isinstance(node, ast.FunctionDef)
                          and node.name == '_oryn_ownership_event')
            method.decorator_list = []
            events, warnings, incomplete = [], [], []
            namespace = {'Request': object,
                         'logger': types.SimpleNamespace(warning=warnings.append)}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                         '<pinned-scheduler>', 'exec'), namespace)
            connector = types.SimpleNamespace(
                oryn_ownership_event=lambda request, blocks, event: events.append((request, blocks, event)),
                oryn_ownership_incomplete=lambda: incomplete.append(True))
            request = types.SimpleNamespace(request_id='request')
            owner = types.SimpleNamespace(connector=connector,
                                          kv_cache_manager=types.SimpleNamespace(get_blocks=lambda _: 'blocks'))
            namespace['_oryn_ownership_event'](owner, request, 'allocated')
            self.assertEqual(events, [(request, 'blocks', 'allocated')])
            namespace['_oryn_ownership_event'](owner, request, 'preempted')
            self.assertEqual(events[-1], (request, None, 'preempted'))
            owner.kv_cache_manager.get_blocks = lambda _: (_ for _ in ()).throw(RuntimeError('private'))
            namespace['_oryn_ownership_event'](owner, request, 'allocated')
            self.assertEqual(incomplete, [True])
            self.assertEqual(len(warnings), 1)
            self.assertNotIn('private', warnings[0])
            owner.connector = None
            namespace['_oryn_ownership_event'](owner, request, 'allocated')
            self.assertEqual(len(warnings), 1)
            self.assertEqual(apply(root, 'revert', 'session-kv-ownership-events')['state'], 'original')
            self.assertEqual(target.read_bytes(), source.read_bytes())


if __name__ == '__main__':
    unittest.main()
