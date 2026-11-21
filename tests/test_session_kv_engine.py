"""End-to-end contract for the session KV callbacks without vLLM.

A fake engine drives the documented scheduler order:

    on_new_request -> lookup(keys) -> prepare_load -> complete_load
    -> (step boundary) -> on_schedule_end -> on_request_finished

Block ownership is supplied through ``SessionRequestTracker.touch``, standing
in for the connector bridge that will map job keys to block ids in P0.3.
Nothing here imports vLLM or touches a GPU.
"""
import threading
import unittest
from types import SimpleNamespace

from budian.session_kv import SESSION_KEY, BlockClaim, SessionKVRegistry
from budian.session_kv_manager import SessionAwareManager
from budian.session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def set(self, value):
        self.now = value


class FakeNative:
    def __init__(self):
        self.calls = []
        self.lookup_result = SimpleNamespace(name='HIT')
        self.lock = threading.Lock()
        self.raise_on = None

    def _call(self, name, *args):
        self.calls.append(name)
        if self.raise_on == name:
            raise OSError(f'{name} failed')

    def on_new_request(self, context):
        self._call('on_new_request')

    def lookup(self, key, context):
        self._call('lookup')
        return self.lookup_result

    def touch(self, keys, context):
        self._call('touch')

    def prepare_load(self, keys, context):
        self._call('prepare_load')

    def complete_load(self, keys, context):
        self._call('complete_load')

    def prepare_store(self, keys, context):
        self._call('prepare_store')

    def complete_store(self, keys, context):
        self._call('complete_store')

    def on_request_finished(self, context):
        self._call('on_request_finished')

    def on_schedule_end(self, context):
        self._call('on_schedule_end')


class FakeEngine:
    def __init__(self, manager, tracker, clock):
        self.manager = manager
        self.tracker = tracker
        self.clock = clock

    def admit(self, req_id, session, block_ids, keys):
        context = SimpleNamespace(req_id=req_id,
                                  kv_transfer_params={SESSION_KEY: session} if session else {})
        self.manager.on_new_request(context)
        # Stand-in for the P0.3 connector bridge: after allocation the scheduler
        # knows which blocks and offload keys belong to this request.
        self.tracker.touch(req_id, claims=[BlockClaim(block, 0) for block in block_ids],
                           keys=tuple(keys), now=self.clock())
        for key in keys:
            self.manager.lookup(key, context)
        self.manager.prepare_load(keys, context)
        self.manager.complete_load(keys, context)
        return context

    def finish(self, context):
        self.manager.on_request_finished(context)

    def step(self):
        self.manager.on_schedule_end(SimpleNamespace())


class EngineContractTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        self.tracker = SessionRequestTracker(self.registry, self.clock, secret=b'fixture')
        self.gpu_calls = []
        self.cpu_calls = []
        self.fail_gpu = False
        self.gpu_error = OSError

        def evict_gpu(ids):
            self.gpu_calls.append(set(ids))
            if self.fail_gpu:
                raise self.gpu_error('cuda failure')

        self.executor = SessionEvictionExecutor(self.registry, evict_gpu,
                                                self.cpu_calls.append, self.clock)
        self.native = FakeNative()
        self.manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock)
        self.engine = FakeEngine(self.manager, self.tracker, self.clock)

    def digest(self, session='s1'):
        return self.tracker.digest(session)

    def test_the_full_loop_follows_the_documented_callback_order(self):
        context = self.engine.admit('r1', 's1', [10, 11], [b'k1', b'k2'])
        self.engine.finish(context)
        self.engine.step()
        self.assertEqual(self.native.calls,
                         ['on_new_request', 'lookup', 'lookup', 'prepare_load',
                          'complete_load', 'on_request_finished', 'on_schedule_end'])
        self.assertEqual(self.gpu_calls, [])
        record = self.registry.get(self.digest())
        self.assertEqual(sorted(record.claims), [10, 11])
        self.assertEqual(tuple(record.offload_keys), (b'k1', b'k2'))
        self.assertEqual(record.phase, 'gpu')

    def test_gpu_then_cpu_reclamation_happens_at_the_documented_boundaries(self):
        self.engine.finish(self.engine.admit('r1', 's1', [10, 11], [b'k1', b'k2']))
        self.clock.set(599)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [])
        self.clock.set(600)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [{10, 11}])
        self.assertEqual(self.registry.get(self.digest()).phase, 'cpu')
        self.clock.set(1799)
        self.engine.step()
        self.assertEqual(self.cpu_calls, [])
        self.clock.set(1800)
        self.engine.step()
        self.assertEqual(self.cpu_calls, [(b'k1', b'k2')])
        self.assertEqual(self.registry.get(self.digest()).phase, 'expired')
        self.engine.step()
        self.assertEqual(self.registry.stats()['records'], 0)

    def test_an_active_request_blocks_eviction_until_it_finishes(self):
        context = self.engine.admit('r1', 's1', [10], [b'k1'])
        self.clock.set(600)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [])
        self.engine.finish(context)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [])
        self.clock.set(1200)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [{10}])

    def test_a_later_hit_restarts_both_idle_clocks(self):
        self.engine.finish(self.engine.admit('r1', 's1', [10], [b'k1']))
        self.clock.set(500)
        self.engine.finish(self.engine.admit('r2', 's1', [11], [b'k2']))
        self.clock.set(1099)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [])
        self.clock.set(1100)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [{10, 11}])
        self.assertEqual(self.registry.get(self.digest()).cpu_deadline, 2300)

    def test_two_concurrent_requests_keep_the_session_busy(self):
        first = self.engine.admit('r1', 's1', [10], [b'k1'])
        second = self.engine.admit('r2', 's1', [11], [b'k2'])
        self.engine.finish(first)
        self.clock.set(700)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [])
        self.engine.finish(second)
        self.clock.set(1300)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [{10, 11}])

    def test_a_transient_eviction_failure_is_retried_on_the_next_step(self):
        self.engine.finish(self.engine.admit('r1', 's1', [10], [b'k1']))
        self.clock.set(600)
        self.fail_gpu = True
        self.engine.step()
        self.assertEqual(self.registry.get(self.digest()).phase, 'gpu')
        self.assertEqual(self.registry.stats()['failed_evictions'], 1)
        self.fail_gpu = False
        self.engine.step()
        self.assertEqual(self.gpu_calls, [{10}, {10}])
        self.assertEqual(self.registry.get(self.digest()).phase, 'cpu')

    def test_a_permanent_failure_blocks_the_session_until_rotation(self):
        self.engine.finish(self.engine.admit('r1', 's1', [10], [b'k1']))
        self.clock.set(600)
        self.fail_gpu = True
        self.gpu_error = MemoryError
        self.engine.step()
        self.assertTrue(self.registry.get(self.digest()).blocked)
        self.assertEqual(self.registry.stats()['blocked_records'], 1)
        self.clock.set(6000)
        self.engine.step()
        self.assertEqual(self.gpu_calls, [{10}])
        self.registry.rotate(1)
        self.assertEqual(self.registry.stats()['records'], 0)
