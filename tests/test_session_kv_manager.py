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
