import ast
import inspect
import os
from pathlib import Path
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from budian.session_kv import BlockClaim, SessionKVRegistry
from budian.session_kv_manager import SESSION_KEY, SessionAwareManager
from budian.session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def set(self, value):
        self.now = value


class FakeNative:
    def __init__(self, lookup_result='MISS'):
        self.calls = []
        self.lookup_result = SimpleNamespace(name=lookup_result)
        self.lock = threading.Lock()
        self.raise_on = None

    def _call(self, name, *args):
        self.calls.append((name, args))
        if self.raise_on == name:
            raise OSError(f'{name} failed')
        return f'{name}-result'

    def on_new_request(self, context):
        return self._call('on_new_request', context)

    def lookup(self, key, context):
        self.calls.append(('lookup', (key, context)))
        return self.lookup_result

    def touch(self, keys, context):
        return self._call('touch', keys, context)

    def prepare_load(self, keys, context):
        return self._call('prepare_load', keys, context)

    def complete_load(self, keys, context):
        return self._call('complete_load', keys, context)

    def prepare_store(self, keys, context):
        return self._call('prepare_store', keys, context)

    def complete_store(self, keys, context):
        return self._call('complete_store', keys, context)

    def on_request_finished(self, context):
        return self._call('on_request_finished', context)

    def reset_cache(self):
        return self._call('reset_cache')

    def get_stats(self):
        return self._call('get_stats')

    def config_info(self):
        return self._call('config_info')

    def take_events(self):
        return self._call('take_events')

    def shutdown(self):
        return self._call('shutdown')

    def has_pending_work(self):
        return self._call('has_pending_work')

    def on_schedule_end(self, context):
        return self._call('on_schedule_end', context)


def context(req_id='r1', session='s1'):
    return SimpleNamespace(req_id=req_id, kv_transfer_params={SESSION_KEY: session} if session is not None else {})


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        self.tracker = SessionRequestTracker(self.registry, self.clock, secret=b'fixture')
        self.gpu_calls = []
        self.cpu_calls = []
        self.executor = SessionEvictionExecutor(self.registry, self.gpu_calls.append,
                                                self.cpu_calls.append, self.clock)
        self.native = FakeNative()
        self.manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock)

    def test_every_call_is_delegated_unchanged(self):
        ctx = context()
        self.assertEqual(self.manager.on_new_request(ctx), 'on_new_request-result')
        self.assertEqual(self.manager.touch(('k1',), ctx), 'touch-result')
        self.assertEqual(self.manager.prepare_store(('k1',), ctx), 'prepare_store-result')
        self.assertEqual(self.manager.complete_store(('k1',), ctx), 'complete_store-result')
        self.assertEqual(self.manager.on_schedule_end('meta'), 'on_schedule_end-result')
        self.assertEqual([name for name, _ in self.native.calls],
                         ['on_new_request', 'touch', 'prepare_store', 'complete_store', 'on_schedule_end'])
        self.assertIs(self.manager.lock, self.native.lock)

    def test_a_session_is_hashed_and_tracked(self):
        result = self.manager.on_new_request(context())
        self.assertEqual(result, 'on_new_request-result')
        self.assertEqual(self.tracker.digest_for('r1'), self.tracker.digest('s1'))
        self.assertIn(self.tracker.digest('s1'), self.registry._records)
        self.assertNotIn('s1', repr(self.registry.stats()))

    def test_a_request_without_a_session_is_isolated(self):
        self.manager.on_new_request(context(session=None))
        self.assertIsNone(self.tracker.digest_for('r1'))
        self.assertEqual(self.registry.stats()['records'], 0)

    def test_native_new_request_failure_releases_session_reference(self):
        self.native.raise_on = 'on_new_request'
        with self.assertRaises(OSError):
            self.manager.on_new_request(context())
        self.assertEqual(self.tracker.stats()['active_requests'], 0)
        self.assertFalse(self.registry.get(self.tracker.digest('s1')).busy)

    def test_lookup_hits_touch_the_session_and_misses_do_not(self):
        self.manager.on_new_request(context())
        self.manager.lookup('k1', context())
        self.assertEqual(self.tracker.stats()['hits'], 0)
        self.native.lookup_result = SimpleNamespace(name='HIT')
        self.manager.lookup('k1', context())
        self.assertEqual(self.tracker.stats()['hits'], 0)
        self.manager.on_schedule_end('meta')
        self.assertEqual(self.tracker.stats()['hits'], 1)
        digest = self.tracker.digest('s1')
        self.assertEqual(tuple(self.registry.get(digest).offload_keys), ('k1',))

    def test_prepare_load_pins_and_a_failure_unpins(self):
        self.manager.on_new_request(context())
        digest = self.tracker.digest('s1')
        self.manager.prepare_load(('k1',), context())
        self.assertEqual(self.registry.get(digest).pins, 1)
        self.manager.complete_load(('k1',), context())
        self.assertEqual(self.registry.get(digest).pins, 0)
        self.native.raise_on = 'prepare_load'
        with self.assertRaises(OSError):
            self.manager.prepare_load(('k1',), context())
        self.assertEqual(self.registry.get(digest).pins, 0)

    def test_complete_load_unpins_and_records_a_hit(self):
        self.manager.on_new_request(context())
        digest = self.tracker.digest('s1')
        self.manager.prepare_load(('k1',), context())
        self.manager.complete_load(('k1',), context())
        record = self.registry.get(digest)
        self.assertEqual(record.pins, 0)
        self.assertEqual(tuple(record.offload_keys), ('k1',))

    def test_complete_store_records_resident_keys(self):
        self.manager.on_new_request(context())
        self.manager.complete_store(('k1', 'k2'), context())
        self.assertEqual(tuple(self.registry.get(self.tracker.digest('s1')).offload_keys), ('k1', 'k2'))

    def test_request_finished_is_recorded_even_when_the_native_call_fails(self):
        self.manager.on_new_request(context())
        self.native.raise_on = 'on_request_finished'
        with self.assertRaises(OSError):
            self.manager.on_request_finished(context())
        self.assertIsNone(self.tracker.digest_for('r1'))
        self.assertEqual(self.tracker.stats()['active_requests'], 0)

    def test_schedule_end_sweeps_only_after_a_successful_native_call(self):
        digest = self.tracker.digest('s1')
        self.registry.begin(digest, now=0)
        self.registry.hit(digest, [BlockClaim(4, 0)], now=0, keys=('k1',))
        self.registry.finish(digest, now=0)
        self.clock.set(601)
        self.manager.on_schedule_end('meta')
        self.assertEqual(self.gpu_calls, [{4}])
        self.assertEqual(self.registry.get(digest).phase, 'cpu')

        self.registry.begin('other', now=700)
        self.registry.hit('other', [BlockClaim(9, 0)], now=700)
        self.registry.finish('other', now=700)
        self.clock.set(1301)
        self.native.raise_on = 'on_schedule_end'
        with self.assertRaises(OSError):
            self.manager.on_schedule_end('meta')
        self.assertEqual(self.gpu_calls, [{4}])
        self.assertEqual(self.registry.get('other').phase, 'gpu')

    def test_real_offload_keys_are_bytes(self):
        self.manager.on_new_request(context())
        self.native.lookup_result = SimpleNamespace(name='HIT')
        key = b'\x00\x01\x02\x03'
        self.manager.lookup(key, context())
        self.manager.on_schedule_end('meta')
        self.assertEqual(tuple(self.registry.get(self.tracker.digest('s1')).offload_keys), (key,))
        self.manager.complete_load((key,), context())
        self.assertEqual(tuple(self.registry.get(self.tracker.digest('s1')).offload_keys), (key,))

    def test_generator_inputs_are_materialized_once_before_delegation(self):
        self.manager.on_new_request(context())
        self.manager.touch((key for key in (b'k1', b'k2')), context())
        name, args = self.native.calls[-1]
        self.assertEqual(name, 'touch')
        self.assertEqual(tuple(args[0]), (b'k1', b'k2'))
        self.manager.on_schedule_end('meta')
        self.assertEqual(tuple(self.registry.get(self.tracker.digest('s1')).offload_keys), (b'k1', b'k2'))

    def test_a_context_without_a_request_id_only_delegates(self):
        ctx = SimpleNamespace(kv_transfer_params={SESSION_KEY: 's1'})
        self.manager.touch((b'k1',), ctx)
        self.manager.complete_store((b'k1',), ctx)
        self.assertEqual([name for name, _ in self.native.calls], ['touch', 'complete_store'])

    def test_per_key_lookups_are_buffered_and_flushed_once_per_step(self):
        self.manager.on_new_request(context())
        self.native.lookup_result = SimpleNamespace(name='HIT')
        for index in range(256):
            self.manager.lookup(index.to_bytes(4, 'big'), context())
        digest = self.tracker.digest('s1')
        self.assertEqual(tuple(self.registry.get(digest).offload_keys), ())
        self.assertEqual(self.tracker.stats()['hits'], 0)
        self.manager.on_schedule_end('meta')
        record = self.registry.get(digest)
        self.assertEqual(len(record.offload_keys), 256)
        self.assertEqual(self.tracker.stats()['hits'], 1)

    def test_the_hot_path_stays_linear_for_a_264k_prefix(self):
        import time
        self.manager.on_new_request(context())
        self.native.lookup_result = SimpleNamespace(name='HIT')
        started = time.perf_counter()
        for index in range(8192):
            self.manager.lookup(index.to_bytes(4, 'big'), context())
        self.manager.on_schedule_end('meta')
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 5.0, f'per-key bookkeeping took {elapsed:.2f}s')
        self.assertEqual(len(self.registry.get(self.tracker.digest('s1')).offload_keys), 8192)

    def test_finish_flushes_buffered_keys_before_the_request_is_dropped(self):
        self.manager.on_new_request(context())
        self.native.lookup_result = SimpleNamespace(name='HIT')
        self.manager.lookup(b'k1', context())
        self.manager.on_request_finished(context())
        self.assertIsNone(self.tracker.digest_for('r1'))
        self.assertEqual(tuple(self.registry.get(self.tracker.digest('s1')).offload_keys), (b'k1',))

    def test_off_mode_is_pure_delegation(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock, mode='off')
        ctx = context()
        manager.on_new_request(ctx)
        manager.lookup(b'k1', ctx)
        manager.complete_store((b'k1',), ctx)
        manager.on_request_finished(ctx)
        manager.on_schedule_end('meta')
        self.assertEqual(self.tracker.stats()['active_requests'], 0)
        self.assertEqual(self.registry.stats()['records'], 0)
        self.assertEqual([name for name, _ in self.native.calls],
                         ['on_new_request', 'lookup', 'complete_store',
                          'on_request_finished', 'on_schedule_end'])

    def test_observe_mode_counts_plans_without_executing_them(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock, mode='observe')
        manager.on_new_request(context())
        digest = self.tracker.digest('s1')
        self.tracker.touch('r1', claims=[BlockClaim(7, 0)], keys=(b'k1',), now=0)
        self.tracker.finish('r1', now=0)
        self.clock.set(600)
        manager.on_schedule_end('meta')
        self.assertEqual(self.gpu_calls, [])
        self.assertEqual(manager.stats()['observed_plans'], 1)
        self.assertEqual(self.registry.get(digest).phase, 'gpu')
        manager.on_schedule_end('meta')
        self.assertEqual(manager.stats()['observed_plans'], 2)

    def test_enforce_is_the_default_mode(self):
        self.assertEqual(self.manager.mode, 'enforce')
        self.assertEqual(self.manager.stats()['mode'], 'enforce')

    def test_an_abandoned_request_is_released_when_the_age_limit_is_set(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                      request_max_age_seconds=100)
        manager.on_new_request(context())
        self.clock.set(99)
        manager.on_schedule_end('meta')
        self.assertEqual(self.tracker.stats()['active_requests'], 1)
        self.clock.set(100)
        manager.on_schedule_end('meta')
        self.assertEqual(self.tracker.stats()['active_requests'], 0)
        self.assertEqual(manager.stats()['stale_requests'], 1)
        self.assertFalse(self.registry.get(self.tracker.digest('s1')).busy)

    def test_stale_sweep_is_disabled_by_default(self):
        self.manager.on_new_request(context())
        self.clock.set(10 ** 9)
        self.manager.on_schedule_end('meta')
        self.assertEqual(self.tracker.stats()['active_requests'], 1)

    def test_invalid_request_age_is_rejected(self):
        for value in (0, -1, True, float('nan'), float('inf'), 'x'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                    request_max_age_seconds=value)

    def test_the_key_buffer_is_flushed_when_it_reaches_the_limit(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                      key_buffer_limit=4)
        manager.on_new_request(context())
        self.native.lookup_result = SimpleNamespace(name='HIT')
        for index in range(10):
            manager.lookup(index.to_bytes(4, 'big'), context())
        digest = self.tracker.digest('s1')
        self.assertGreaterEqual(manager.stats()['flushes'], 2)
        self.assertEqual(len(self.registry.get(digest).offload_keys), 8)
        manager.on_schedule_end('meta')
        self.assertEqual(len(self.registry.get(digest).offload_keys), 10)

    def test_invalid_buffer_limit_is_rejected(self):
        for value in (0, -1, True, 1.5, 'x'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                    key_buffer_limit=value)

    def test_a_long_prefix_split_into_many_flushes_stays_linear(self):
        import time
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                      key_buffer_limit=16)
        manager.on_new_request(context())
        self.native.lookup_result = SimpleNamespace(name='HIT')
        keys = [index.to_bytes(4, 'big') for index in range(16000)]
        started = time.perf_counter()
        for key in keys:
            manager.lookup(key, context())
        manager.on_schedule_end('meta')
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0, f'multi-flush bookkeeping took {elapsed:.2f}s')
        self.assertEqual(len(self.registry.get(self.tracker.digest('s1')).offload_keys), 16000)

    def test_observe_mode_does_not_mutate_phase_or_prune(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock, mode='observe')
        manager.on_new_request(context())
        digest = self.tracker.digest('s1')
        self.tracker.finish('r1', now=0)
        self.clock.set(600)
        manager.on_schedule_end('meta')
        self.assertEqual(self.registry.get(digest).phase, 'gpu')
        self.assertEqual(manager.stats()['observed_plans'], 0)
        self.clock.set(10 ** 6)
        manager.on_schedule_end('meta')
        self.assertEqual(self.registry.get(digest).phase, 'gpu')

    def test_an_isolated_lookup_does_not_buffer_keys(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock)
        manager.on_new_request(context(session=None))
        self.native.lookup_result = SimpleNamespace(name='HIT')
        manager.lookup(b'k1', context(session=None))
        self.assertEqual(manager._pending, {})

    def test_a_missing_native_raises_attribute_error(self):
        instance = object.__new__(SessionAwareManager)
        with self.assertRaises(AttributeError):
            instance.does_not_exist
        with self.assertRaises(AttributeError):
            instance._private

    def test_invalid_mode_is_rejected(self):
        for mode in ('', 'on', None, True):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                SessionAwareManager(self.native, self.tracker, self.executor, self.clock, mode=mode)

    def test_observe_logs_are_rate_limited_and_content_free(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock, mode='observe')
        self.tracker.start('r1', 's1', now=0)
        self.tracker.touch('r1', claims=[BlockClaim(9, 0)], keys=(b'k1',), now=0)
        self.tracker.finish('r1', now=0)
        logged_total = 0
        for now in (600, 610, 620, 660, 700, 760):
            self.clock.set(now)
            with patch('budian.session_kv_manager.logger.info') as info:
                manager.on_schedule_end('meta')
            logged_total += sum(1 for call in info.call_args_list if 'due plans' in call.args[0])
            for call in info.call_args_list:
                self.assertNotIn('s1', call.args)
                self.assertNotIn(b'k1', call.args)
        self.assertEqual(logged_total, 3)  # first sweep at 600, then 660 and 760
        self.assertEqual(manager.stats()['observe_logs'], 3)

    def test_invalid_sessions_are_rejected_without_storing_them(self):
        for value in (5, ['x'], 'x' * 257):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.manager.on_new_request(context(session=value))
        self.assertEqual(self.registry.stats()['records'], 0)
        missing = SimpleNamespace(req_id='r2', kv_transfer_params=None)
        self.assertIsNone(self.manager.session(missing))

    def test_invalid_dependencies_are_rejected(self):
        with self.assertRaises(ValueError):
            SessionAwareManager(object(), self.tracker, self.executor, self.clock)
        with self.assertRaises(ValueError):
            SessionAwareManager(self.native, object(), self.executor, self.clock)
        with self.assertRaises(ValueError):
            SessionAwareManager(self.native, self.tracker, object(), self.clock)
        with self.assertRaises(ValueError):
            SessionAwareManager(self.native, self.tracker, self.executor, None)
        with self.assertRaises(ValueError):
            SessionAwareManager(self.native, self.tracker, self.executor, self.clock, hit_names=[])

    def test_the_rest_of_the_manager_surface_is_delegated(self):
        for name in ('reset_cache', 'get_stats', 'config_info', 'take_events', 'shutdown', 'has_pending_work'):
            with self.subTest(name=name):
                self.assertEqual(getattr(self.manager, name)(), f'{name}-result')
        with self.assertRaises(AttributeError):
            self.manager.does_not_exist

    def test_a_context_without_a_request_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.on_new_request(SimpleNamespace(kv_transfer_params={}))
        with self.assertRaises(ValueError):
            self.manager.on_new_request(SimpleNamespace(req_id='', kv_transfer_params={}))


class FakeStepNative:
    """Native manager with the vLLM 1c6a23c (step) protocol surface.

    It has no ``touch`` and requires the keyword-only ``trigger`` arguments,
    mirroring ``vllm/v1/kv_offload/cpu/manager.py:305,491`` in the new snapshot.
    """

    def __init__(self):
        self.calls = []
        self.lookup_result = SimpleNamespace(name='HIT')
        self.lock = threading.Lock()
        self.commit_result = {b'k1': SimpleNamespace(name='HOST')}
        self.step_result = SimpleNamespace(pending=False, events=[], stats=None)
        self.store_result = 'prepare_store-result'

    def on_new_request(self, context):
        self.calls.append(('on_new_request', (context,)))

    def lookup(self, key, context):
        self.calls.append(('lookup', (key, context)))
        return self.lookup_result

    def commit_hits(self, keys, context):
        self.calls.append(('commit_hits', (tuple(keys), context)))
        return self.commit_result if keys else None

    def prepare_load(self, keys, context):
        self.calls.append(('prepare_load', (tuple(keys), context)))

    def prepare_store(self, keys, context, *, trigger):
        self.calls.append(('prepare_store', (tuple(keys), context, trigger)))
        return self.store_result

    def complete_store(self, keys, context, *, trigger, success=True):
        self.calls.append(('complete_store', (tuple(keys), context, trigger, success)))
        return 'complete_store-result'

    def on_request_finished(self, context):
        self.calls.append(('on_request_finished', (context,)))

    def on_schedule_end(self, context):
        self.calls.append(('on_schedule_end', (context,)))

    def on_step_end(self, context):
        self.calls.append(('on_step_end', (context,)))
        return self.step_result


def completed(keys, ctx, trigger=None, success=True):
    return SimpleNamespace(keys=tuple(keys), req_context=ctx, trigger=trigger, success=success)


def group_key(group, tag=b'\xab'):
    return tag * 8 + group.to_bytes(4, 'big')


class StepProtocolTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        self.tracker = SessionRequestTracker(self.registry, self.clock, secret=b'fixture')
        self.gpu_calls = []
        self.cpu_calls = []
        self.executor = SessionEvictionExecutor(self.registry, self.gpu_calls.append,
                                                self.cpu_calls.append, self.clock)
        self.native = FakeStepNative()
        self.manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                           mode='observe')

    def test_a_new_native_manager_without_touch_is_accepted(self):
        self.assertEqual(self.manager.protocol, 'step')
        self.assertEqual(self.manager.stats()['protocol'], 'step')
        self.assertFalse(hasattr(self.native, 'touch'))

    def test_prepare_store_requires_and_forwards_the_keyword_trigger(self):
        ctx = context()
        self.assertEqual(self.manager.prepare_store((b'k1',), ctx, trigger='ON_COMPUTE'),
                         'prepare_store-result')
        self.assertEqual(self.native.calls[-1], ('prepare_store', ((b'k1',), ctx, 'ON_COMPUTE')))

    def test_drain_is_forwarded_only_when_supported(self):
        ctx = context()
        with self.assertRaisesRegex(ValueError, 'does not support draining'):
            self.manager.prepare_store((b'k1',), ctx, trigger='ON_COMPUTE', drain=True)

        class DrainNative(FakeStepNative):
            def prepare_store(self, keys, context, *, trigger, drain=False):
                self.calls.append(('prepare_store', (tuple(keys), context, trigger, drain)))
                return 'drained'

        native = DrainNative()
        manager = SessionAwareManager(native, self.tracker, self.executor, self.clock, mode='observe')
        self.assertEqual(manager.prepare_store((b'k1',), ctx, trigger='ON_COMPUTE', drain=True), 'drained')
        self.assertEqual(native.calls[-1], ('prepare_store', ((b'k1',), ctx, 'ON_COMPUTE', True)))

    def test_complete_store_forwards_trigger_and_success(self):
        ctx = context()
        self.manager.complete_store((b'k1',), ctx, trigger='ON_HANDOFF', success=False)
        self.assertEqual(self.native.calls[-1],
                         ('complete_store', ((b'k1',), ctx, 'ON_HANDOFF', False)))

    def test_commit_hits_records_only_committed_keys(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        self.assertIs(self.manager.commit_hits((b'k1',), ctx), self.native.commit_result)
        self.assertEqual(self.native.calls[-1][0], 'commit_hits')
        self.assertEqual(self.manager.stats()['committed_hits'], 1)
        self.assertIsNone(self.manager.commit_hits((), ctx))  # release, not a hit
        self.assertEqual(self.manager.stats()['committed_hits'], 1)
        self.manager.on_schedule_end('meta')
        record = self.registry.get(self.tracker.digest('s1'))
        self.assertEqual(tuple(record.offload_keys), (b'k1',))

    def test_on_step_end_completes_load_and_store_transfers(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        digest = self.tracker.digest('s1')
        self.manager.prepare_load((b'load',), ctx)
        self.assertEqual(self.registry.get(digest).pins, 1)
        self.native.store_result = SimpleNamespace(keys_to_store=[b'store'])
        self.manager.prepare_store((b'store',), ctx, trigger='ON_COMPUTE')
        self.native.store_result = SimpleNamespace(keys_to_store=[b'failed'])
        self.manager.prepare_store((b'failed',), ctx, trigger='ON_HANDOFF')
        step_context = SimpleNamespace(transfers=(
            completed((b'load',), ctx),
            completed((b'store',), ctx, trigger='ON_COMPUTE'),
            completed((b'failed',), ctx, trigger='ON_HANDOFF', success=False),
        ))
        self.assertIs(self.manager.on_step_end(step_context), self.native.step_result)
        self.assertEqual(self.native.calls[-1][0], 'on_step_end')
        record = self.registry.get(digest)
        self.assertEqual(record.pins, 0)
        self.assertEqual(tuple(record.offload_keys), (b'load', b'store'))
        self.assertEqual(self.manager.stats()['completed_loads'], 1)
        self.assertEqual(self.manager.stats()['completed_stores'], 2)

    def test_a_failed_load_releases_the_pin_without_claiming_the_keys(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        digest = self.tracker.digest('s1')
        self.manager.prepare_load((b'load',), ctx)
        self.manager.on_step_end(SimpleNamespace(transfers=(
            completed((b'load',), ctx, success=False),
        )))
        record = self.registry.get(digest)
        self.assertEqual(record.pins, 0)
        self.assertEqual(tuple(record.offload_keys), ())
        self.assertEqual(self.manager.stats()['completed_loads'], 1)

    def test_touch_falls_back_to_local_bookkeeping_without_a_native_hook(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        self.assertIsNone(self.manager.touch((b'k1',), ctx))
        self.assertFalse([name for name, _ in self.native.calls if name == 'touch'])
        self.manager.on_schedule_end('meta')
        self.assertEqual(tuple(self.registry.get(self.tracker.digest('s1')).offload_keys), (b'k1',))

    def test_step_protocol_requires_commit_hits_and_on_step_end(self):
        class MissingCommit:
            def __init__(self):
                for name in ('on_new_request', 'lookup', 'prepare_load', 'prepare_store',
                             'on_request_finished', 'on_schedule_end', 'on_step_end'):
                    setattr(self, name, lambda *args, **kwargs: None)
                self.lock = threading.Lock()
        with self.assertRaisesRegex(ValueError, 'commit_hits'):
            SessionAwareManager(MissingCommit(), self.tracker, self.executor, self.clock)

    def test_legacy_native_keeps_the_old_callbacks_as_fallback(self):
        native = FakeNative()
        manager = SessionAwareManager(native, self.tracker, self.executor, self.clock)
        self.assertEqual(manager.protocol, 'legacy')
        self.assertIsNone(manager.commit_hits((b'k1',), context()))
        self.assertIsNone(manager.on_step_end(SimpleNamespace(transfers=())))
        self.assertFalse([name for name, _ in native.calls if name in ('commit_hits', 'on_step_end')])

    def test_every_step_protocol_delegation_preserves_native_returns(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        self.assertIsNone(self.manager.prepare_load((b'k1',), ctx))
        self.assertEqual(self.manager.prepare_store((b'k1',), ctx, trigger='ON_COMPUTE'),
                         'prepare_store-result')
        self.assertIsNone(self.manager.on_schedule_end('meta'))


class HybridStateSkipTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        self.tracker = SessionRequestTracker(self.registry, self.clock, secret=b'fixture')
        self.gpu_calls = []
        self.cpu_calls = []
        self.executor = SessionEvictionExecutor(self.registry, self.gpu_calls.append,
                                                self.cpu_calls.append, self.clock)
        self.native = FakeNative()

    def test_recurrent_state_groups_are_excluded_from_session_ownership(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                      mode='observe', skip_groups=(1,))
        self.assertEqual(manager.skip_groups, (1,))
        manager.on_new_request(context())
        attention, recurrent = group_key(0), group_key(1)
        manager.touch((attention, recurrent), context())
        manager.on_schedule_end('meta')
        record = self.registry.get(self.tracker.digest('s1'))
        self.assertEqual(tuple(record.offload_keys), (attention,))
        self.assertEqual(manager.stats()['skipped_group_keys'], 1)

    def test_undecodable_keys_are_skipped_when_a_skip_list_is_active(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                      mode='observe', skip_groups=(1,))
        manager.on_new_request(context())
        attention = group_key(0)
        manager.touch((attention, 'opaque-key', 7), context())
        manager.on_schedule_end('meta')
        self.assertEqual(tuple(self.registry.get(self.tracker.digest('s1')).offload_keys),
                         (attention,))
        self.assertEqual(manager.stats()['skipped_group_keys'], 2)

    def test_enforce_never_plans_recurrent_state_for_cpu_eviction(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                      skip_groups=(1,))
        manager.on_new_request(context())
        attention, recurrent = group_key(0), group_key(1)
        manager.touch((attention, recurrent), context())
        self.manager_finish(manager)
        self.clock.set(601)
        manager.on_schedule_end('meta')   # gpu -> cpu bookkeeping, nothing cached on GPU
        self.clock.set(2500)
        manager.on_schedule_end('meta')   # cpu idle deadline: session-owned keys only
        self.assertEqual(self.cpu_calls, [(attention,)])

    def manager_finish(self, manager):
        manager.on_request_finished(context())

    def test_without_skip_groups_all_keys_stay_session_owned(self):
        manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                      mode='observe')
        manager.on_new_request(context())
        keys = (group_key(0), group_key(1))
        manager.touch(keys, context())
        manager.on_schedule_end('meta')
        self.assertEqual(tuple(self.registry.get(self.tracker.digest('s1')).offload_keys), keys)
        self.assertEqual(manager.stats()['skipped_group_keys'], 0)

    def test_invalid_skip_groups_are_rejected(self):
        for value in (1, (0, -1), (True,), ('1',)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                    skip_groups=value)


class UpstreamSignatureContractTests(unittest.TestCase):
    """Pin the real vLLM 1c6a23c signatures from the local snapshot."""

    SNAPSHOT = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/root/workspace/vllm-diff/new'))

    def _tree(self, relative, missing_ok=False):
        path = self.SNAPSHOT / relative
        if not path.is_file():
            if missing_ok:
                self.skipTest(f'new vLLM snapshot not available: {path}')
            self.fail(f'missing snapshot file: {path}')
        return ast.parse(path.read_text(encoding='utf-8'))

    @staticmethod
    def _functions(tree, class_name=None):
        body = tree.body
        if class_name is not None:
            body = next(node for node in body
                        if isinstance(node, ast.ClassDef) and node.name == class_name).body
        return {node.name: node for node in body if isinstance(node, ast.FunctionDef)}

    @staticmethod
    def _kwonly(function):
        return [arg.arg for arg in function.args.kwonlyargs]

    def test_new_manager_prepare_store_has_keyword_only_trigger(self):
        manager = self._functions(self._tree('vllm/v1/kv_offload/cpu/manager.py'),
                                  'CPUOffloadingManager')
        self.assertIn('trigger', self._kwonly(manager['prepare_store']))
        self.assertIn('trigger', self._kwonly(manager['complete_store']))
        self.assertIn('success', self._kwonly(manager['complete_store']))
        self.assertIn('on_step_end', manager)

    def test_new_protocol_replaces_the_legacy_completion_callbacks(self):
        base = self._functions(self._tree('vllm/v1/kv_offload/base.py'), 'OffloadingManager')
        self.assertIn('trigger', self._kwonly(base['prepare_store']))
        self.assertIn('commit_hits', base)
        self.assertIn('on_step_end', base)
        self.assertNotIn('touch', base)  # removed with the old completion protocol

    def test_completed_transfer_and_step_context_carry_the_trigger(self):
        tree = self._tree('vllm/v1/kv_offload/base.py')
        classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
        transfer = classes['CompletedTransfer']
        fields = [node.target.id for node in transfer.body if isinstance(node, ast.AnnAssign)]
        self.assertEqual(fields, ['keys', 'req_context', 'trigger', 'success'])
        context = classes['StepEndContext']
        fields = [node.target.id for node in context.body if isinstance(node, ast.AnnAssign)]
        self.assertEqual(fields, ['transfers'])

    def test_scheduler_calls_the_new_manager_protocol(self):
        scheduler = self._tree(
            'vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py')
        calls = {}
        for call in (node for node in ast.walk(scheduler) if isinstance(node, ast.Call)):
            function = call.func
            if not isinstance(function, ast.Attribute):
                continue
            owner = function.value
            if not ((isinstance(owner, ast.Attribute) and owner.attr == 'manager') or
                    (isinstance(owner, ast.Name) and owner.id == 'manager')):
                continue
            calls.setdefault(function.attr, []).append(call)
        self.assertIn('commit_hits', calls)
        self.assertIn('on_step_end', calls)
        self.assertIn('prepare_store', calls)
        self.assertNotIn('complete_load', calls)
        self.assertNotIn('complete_store', calls)
        prepare = calls['prepare_store'][0]
        self.assertIn('trigger', [keyword.arg for keyword in prepare.keywords])

    def test_our_wrapper_signatures_accept_the_new_protocol(self):
        prepare = inspect.signature(SessionAwareManager.prepare_store)
        self.assertEqual(prepare.parameters['trigger'].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(prepare.parameters['drain'].kind, inspect.Parameter.KEYWORD_ONLY)
        complete = inspect.signature(SessionAwareManager.complete_store)
        self.assertEqual(complete.parameters['trigger'].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertEqual(complete.parameters['success'].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertTrue(callable(SessionAwareManager.commit_hits))
        self.assertTrue(callable(SessionAwareManager.on_step_end))


class LateCompletionTests(unittest.TestCase):
    """on_step_end may complete transfers after on_request_finished (new protocol)."""

    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        self.tracker = SessionRequestTracker(self.registry, self.clock, secret=b'fixture')
        self.executor = SessionEvictionExecutor(self.registry, [].append, [].append, self.clock)
        self.native = FakeStepNative()
        self.manager = SessionAwareManager(self.native, self.tracker, self.executor, self.clock,
                                           mode='observe')

    def test_store_transfer_reported_after_request_finished_keeps_ownership(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        digest = self.tracker.digest('s1')
        self.native.store_result = SimpleNamespace(keys_to_store=[b'late'])
        self.manager.prepare_store((b'late',), ctx, trigger='ON_COMPUTE')
        self.manager.on_request_finished(ctx)
        self.assertIsNone(self.tracker.digest_for('r1'))
        self.manager.on_step_end(SimpleNamespace(transfers=(
            completed((b'late',), ctx, trigger='ON_COMPUTE'),
        )))
        self.assertEqual(tuple(self.registry.get(digest).offload_keys), (b'late',))
        self.assertEqual(self.manager.stats()['late_completions'], 1)

    def test_out_of_order_and_failed_stores_release_only_their_own_pins(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        digest = self.tracker.digest('s1')
        self.native.store_result = SimpleNamespace(keys_to_store=[b'a'])
        self.manager.prepare_store((b'a',), ctx, trigger='ON_COMPUTE')
        self.native.store_result = SimpleNamespace(keys_to_store=[b'b'])
        self.manager.prepare_store((b'b',), ctx, trigger='ON_COMPUTE')
        self.manager.on_request_finished(ctx)
        self.assertEqual(self.registry.get(digest).pins, 2)
        self.manager.on_step_end(SimpleNamespace(transfers=(
            completed((b'b',), ctx, trigger='ON_COMPUTE', success=False),)))
        self.assertEqual(self.registry.get(digest).pins, 1)
        self.assertEqual(tuple(self.registry.get(digest).offload_keys), ())
        self.manager.on_step_end(SimpleNamespace(transfers=(
            completed((b'a',), ctx, trigger='ON_COMPUTE'),)))
        self.assertEqual(self.registry.get(digest).pins, 0)
        self.assertEqual(tuple(self.registry.get(digest).offload_keys), (b'a',))

    def test_duplicate_old_store_cannot_unpin_reused_request_id(self):
        old = context(session='s1')
        self.manager.on_new_request(old)
        self.native.store_result = SimpleNamespace(keys_to_store=[b'same'])
        self.manager.prepare_store((b'same',), old, trigger='ON_COMPUTE')
        self.manager.on_request_finished(old)
        new = context(session='s2')
        with self.assertRaisesRegex(ValueError, 'transfer is in flight'):
            self.manager.on_new_request(new)
        old_completion = completed((b'same',), old, trigger='ON_COMPUTE')
        self.manager.on_step_end(SimpleNamespace(transfers=(old_completion,)))
        self.manager.on_new_request(new)
        self.manager.prepare_store((b'same',), new, trigger='ON_COMPUTE')
        self.manager.on_step_end(SimpleNamespace(transfers=(old_completion,)))
        new_record = self.registry.get(self.tracker.digest('s2'))
        self.assertEqual(new_record.pins, 1)
        self.assertEqual(tuple(new_record.offload_keys), ())

    def test_duplicate_old_load_cannot_unpin_reused_request_id(self):
        old = context(session='s1')
        self.manager.on_new_request(old)
        self.manager.prepare_load((b'same',), old)
        self.manager.on_request_finished(old)
        old_completion = completed((b'same',), old)
        self.manager.on_step_end(SimpleNamespace(transfers=(old_completion,)))
        new = context(session='s2')
        self.manager.on_new_request(new)
        self.manager.prepare_load((b'same',), new)
        self.manager.on_step_end(SimpleNamespace(transfers=(old_completion,)))
        new_record = self.registry.get(self.tracker.digest('s2'))
        self.assertEqual(new_record.pins, 1)
        self.assertEqual(tuple(new_record.offload_keys), ())

    def test_load_after_finish_releases_original_record_pin(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        digest = self.tracker.digest('s1')
        self.manager.prepare_load((b'load',), ctx)
        self.manager.on_request_finished(ctx)
        self.manager.on_step_end(SimpleNamespace(transfers=(completed((b'load',), ctx),)))
        self.assertEqual(self.registry.get(digest).pins, 0)
        self.assertEqual(tuple(self.registry.get(digest).offload_keys), (b'load',))

    def test_request_id_cannot_be_reused_until_late_load_finishes(self):
        old = context(session='s1')
        self.manager.on_new_request(old)
        self.manager.prepare_load((b'old',), old)
        self.manager.on_request_finished(old)
        new = context(session='s2')
        with self.assertRaisesRegex(ValueError, 'transfer is in flight'):
            self.manager.on_new_request(new)
        self.manager.on_step_end(SimpleNamespace(transfers=(completed((b'old',), old),)))
        old_record = self.registry.get(self.tracker.digest('s1'))
        self.manager.on_new_request(new)
        self.manager.prepare_load((b'new',), new)
        new_record = self.registry.get(self.tracker.digest('s2'))
        self.assertEqual(old_record.pins, 0)
        self.assertEqual(tuple(old_record.offload_keys), (b'old',))
        self.assertEqual(new_record.pins, 1)
        self.assertEqual(tuple(new_record.offload_keys), ())

    def test_late_load_does_not_touch_recreated_session_record(self):
        ctx = context()
        self.manager.on_new_request(ctx)
        digest = self.tracker.digest('s1')
        self.manager.prepare_load((b'old',), ctx)
        self.manager.on_request_finished(ctx)
        self.registry.forget(digest)
        self.registry.begin(digest, now=1)
        self.registry.pin(digest)
        self.manager.on_step_end(SimpleNamespace(transfers=(completed((b'old',), ctx),)))
        self.assertEqual(self.registry.get(digest).pins, 1)
        self.assertEqual(tuple(self.registry.get(digest).offload_keys), ())

    def test_a_late_completion_for_an_unknown_session_is_ignored(self):
        ctx = context(session=None)  # isolated request: no session record exists
        self.manager.on_new_request(ctx)
        self.manager.on_request_finished(ctx)
        self.manager.on_step_end(SimpleNamespace(transfers=(
            completed((b'late',), ctx, trigger='ON_COMPUTE'),
        )))
        self.assertEqual(self.registry.stats()['records'], 0)
        self.assertEqual(self.manager.stats()['late_completions'], 0)

    def test_the_finished_digest_memory_is_bounded(self):
        from budian.session_kv_manager import FINISHED_DIGEST_LIMIT
        for index in range(FINISHED_DIGEST_LIMIT + 8):
            ctx = context(req_id=f'r{index}', session=f's{index}')
            self.manager.on_new_request(ctx)
            self.manager.on_request_finished(ctx)
        self.assertLessEqual(len(self.manager._finished), FINISHED_DIGEST_LIMIT)

    def test_a_reused_request_id_does_not_reuse_the_old_digest(self):
        self.manager.on_new_request(context())
        self.manager.on_request_finished(context())
        self.assertIn('r1', self.manager._finished)
        self.manager.on_new_request(context(session='s2'))
        self.assertNotIn('r1', self.manager._finished)
        self.assertEqual(self.tracker.digest_for('r1'), self.tracker.digest('s2'))
