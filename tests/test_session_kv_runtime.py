import unittest

from budian.session_kv import BlockClaim, SessionKVRegistry
from budian.session_kv_runtime import SessionEvictionExecutor, SessionRequestTracker


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def set(self, value):
        self.now = value


def claim(block_id):
    return BlockClaim(block_id=block_id, generation=0)


class Recorder:
    def __init__(self):
        self.entries = []
        self.exit_count = 0

    def __enter__(self):
        self.entries.append('enter')
        return self

    def __exit__(self, *exc):
        self.exit_count += 1
        return False


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        self.tracker = SessionRequestTracker(self.registry, self.clock, secret=b'fixture')

    def test_a_session_is_hashed_and_never_stored_in_plain_text(self):
        digest = self.tracker.start('r1', 'user-secret-session', now=0)
        self.assertNotEqual(digest, 'user-secret-session')
        self.assertEqual(len(digest), 64)
        self.assertIn(digest, self.registry._records)
        self.assertNotIn('user-secret-session', repr(self.registry.stats()))

        again = self.tracker.start('r2', 'user-secret-session', now=0)
        self.assertEqual(digest, again)
        other = self.tracker.start('r3', 'another-session', now=0)
        self.assertNotEqual(digest, other)

    def test_requests_without_a_session_are_isolated(self):
        for session in (None, '', '   '):
            with self.subTest(session=session):
                self.assertIsNone(self.tracker.start('r', session, now=0))
                self.assertIsNone(self.tracker.digest_for('r'))
                self.assertIsNone(self.tracker.hit('r', [claim(1)], now=0))
                self.tracker.finish('r', now=0)
        self.assertEqual(self.registry.stats()['records'], 0)
        self.assertEqual(self.tracker.stats()['isolated'], 3)

    def test_repeating_start_is_idempotent_for_the_same_session(self):
        digest = self.tracker.start('r1', 'a', now=0)
        self.assertEqual(self.tracker.start('r1', 'a', now=0), digest)
        self.assertEqual(self.registry.get(digest).active_refs, 1)
        with self.assertRaises(ValueError):
            self.tracker.start('r1', 'b', now=0)
        self.tracker.finish('r1', now=0)
        self.assertEqual(self.tracker.start('r1', 'b', now=0), self.tracker.digest('b'))

    def test_an_isolated_request_cannot_switch_to_a_session(self):
        self.tracker.start('r1', None, now=0)
        self.assertIsNone(self.tracker.start('r1', None, now=0))
        with self.assertRaises(ValueError):
            self.tracker.start('r1', 'a', now=0)

    def test_finish_and_pins_are_idempotent(self):
        self.tracker.start('r1', 'a', now=0)
        self.tracker.finish('r1', now=0)
        self.tracker.finish('r1', now=0)
        self.tracker.finish('missing', now=0)
        self.assertEqual(self.tracker.stats()['finished'], 1)
        self.tracker.start('r2', 'a', now=0)
        self.tracker.pin('r2')
        self.tracker.unpin('r2')
        self.tracker.unpin('r2')
        self.assertEqual(self.registry.get(self.tracker.digest('a')).pins, 0)

    def test_a_hit_records_claims_and_keys_on_the_session(self):
        digest = self.tracker.start('r1', 'a', now=0)
        self.tracker.hit('r1', [claim(3), claim(4)], keys=('k1',), now=1)
        record = self.registry.get(digest)
        self.assertEqual(sorted(record.claims), [3, 4])
        self.assertEqual(tuple(record.offload_keys), ('k1',))
        self.assertEqual(self.tracker.stats()['hits'], 1)

    def test_touch_merges_incremental_activity_for_a_tracked_request(self):
        digest = self.tracker.start('r1', 'a', now=0)
        self.tracker.hit('r1', [claim(3)], keys=('k1',), now=1)
        self.tracker.touch('r1', keys=('k2',), now=2)
        record = self.registry.get(digest)
        self.assertEqual(tuple(record.offload_keys), ('k1', 'k2'))
        self.assertEqual(self.tracker.stats()['hits'], 2)

    def test_touch_on_an_isolated_request_is_a_noop(self):
        self.tracker.start('r1', None, now=0)
        self.assertIsNone(self.tracker.touch('r1', keys=('k1',), now=1))
        self.assertEqual(self.registry.stats()['records'], 0)

    def test_stale_lists_requests_older_than_the_limit(self):
        self.tracker.start('r1', 'a', now=0)
        self.tracker.start('r2', 'b', now=50)
        self.assertEqual(self.tracker.stale(99, 100), [])
        self.assertEqual(self.tracker.stale(100, 100), ['r1'])
        self.assertEqual(self.tracker.stale(150, 100), ['r1', 'r2'])
        self.tracker.finish('r1', now=150)
        self.assertEqual(self.tracker.stale(1000, 100), ['r2'])

    def test_stale_validation(self):
        for value in (0, -1, True, float('nan'), float('inf'), None, 'x'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.tracker.stale(0, value)
        with self.assertRaises(ValueError):
            self.tracker.stale(float('nan'), 10)

    def test_invalid_request_ids_are_rejected(self):
        for req_id in ('', 'x' * 257, None, 5):
            with self.subTest(req_id=req_id), self.assertRaises(ValueError):
                self.tracker.start(req_id, 'a', now=0)
        with self.assertRaises(ValueError):
            self.tracker.digest(5)
        with self.assertRaises(ValueError):
            SessionRequestTracker(self.registry, self.clock, secret=b'')
        with self.assertRaises(ValueError):
            SessionRequestTracker(self.registry, self.clock, secret='text')


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)
        self.gpu_calls = []
        self.cpu_calls = []
        self.active = set()
        self.fail_gpu = False
        self.fail_cpu = False
        self.gpu_error = OSError

    def executor(self, **kwargs):
        def evict_gpu(ids):
            self.gpu_calls.append(ids)
            if self.fail_gpu:
                raise self.gpu_error('cuda failure')

        def drop_cpu(keys):
            self.cpu_calls.append(keys)
            if self.fail_cpu:
                raise OSError('chunk failure')

        return SessionEvictionExecutor(self.registry, evict_gpu, drop_cpu, self.clock,
                                       is_active=lambda block: block in self.active, **kwargs)

    def seed(self, digest='a', now=1, keys=()):
        self.registry.begin(digest, now=0)
        self.registry.hit(digest, [claim(7), claim(8)], now, keys)
        self.registry.finish(digest, now)

    def test_a_due_gpu_plan_is_executed_and_completed(self):
        self.seed()
        executor = self.executor()
        result = executor.sweep(now=601)
        self.assertEqual(result, {'planned': 1, 'executed': 1, 'skipped': 0, 'failed': 0, 'permanent': 0})
        self.assertEqual(self.gpu_calls, [{7, 8}])
        self.assertEqual(self.registry.get('a').phase, 'cpu')
        self.assertEqual(executor.stats()['gpu'], 1)

    def test_a_plan_touching_an_active_block_is_skipped_and_stays_due(self):
        self.seed()
        self.active.add(8)
        executor = self.executor()
        result = executor.sweep(now=601)
        self.assertEqual(result['skipped'], 1)
        self.assertEqual(result['executed'], 0)
        self.assertEqual(self.gpu_calls, [])
        self.assertEqual(self.registry.get('a').phase, 'gpu')
        self.active.clear()
        self.assertEqual(executor.sweep(now=601)['executed'], 1)

    def test_a_failed_gpu_eviction_stays_due_and_is_counted(self):
        self.seed()
        self.fail_gpu = True
        executor = self.executor()
        result = executor.sweep(now=601)
        self.assertEqual(result['failed'], 1)
        self.assertEqual(executor.stats()['failed'], 1)
        self.assertEqual(self.registry.get('a').phase, 'gpu')
        self.assertEqual(self.registry.stats()['failed_evictions'], 1)
        self.fail_gpu = False
        self.assertEqual(executor.sweep(now=601)['executed'], 1)

    def test_a_cpu_plan_drops_offload_keys_not_block_ids(self):
        self.seed(keys=('k1', 'k2'))
        executor = self.executor()
        executor.sweep(now=601)
        self.assertEqual(self.registry.get('a').phase, 'cpu')
        executor.sweep(now=2401)
        self.assertEqual(self.cpu_calls, [('k1', 'k2')])
        self.assertEqual(self.registry.get('a').phase, 'expired')

    def test_a_failed_cpu_drop_stays_due(self):
        self.seed(keys=('k1',))
        executor = self.executor()
        executor.sweep(now=601)
        self.fail_cpu = True
        self.assertEqual(executor.sweep(now=2401)['failed'], 1)
        self.assertEqual(self.registry.get('a').phase, 'cpu')
        self.fail_cpu = False
        self.assertEqual(executor.sweep(now=2401)['executed'], 1)
        self.assertEqual(self.registry.get('a').phase, 'expired')

    def test_the_batch_limit_is_respected(self):
        for name in ('a', 'b', 'c'):
            self.seed(name)
        executor = self.executor(max_batch=2)
        result = executor.sweep(now=601)
        self.assertEqual(result['planned'], 3)
        self.assertEqual(result['executed'], 2)
        self.assertEqual(len(self.gpu_calls), 2)
        executor.sweep(now=601)
        self.assertEqual(len(self.gpu_calls), 3)

    def test_pressure_sweeps_are_oldest_first(self):
        self.seed('old', now=1)
        self.seed('new', now=10)
        executor = self.executor(max_batch=1)
        executor.sweep(now=20, pressure=True)
        self.assertEqual(self.registry.get('old').phase, 'cpu')
        self.assertEqual(self.registry.get('new').phase, 'gpu')

    def test_destructive_calls_hold_the_provided_lock(self):
        self.seed()
        lock = Recorder()
        executor = self.executor(lock=lock)
        executor.sweep(now=601)
        self.assertEqual(lock.entries, ['enter'])
        self.assertEqual(lock.exit_count, 1)

    def test_reactivated_session_invalidates_plan_before_lock(self):
        self.seed()
        registry = self.registry

        class ReactivatingLock:
            def __enter__(self):
                # Simulate a whole request between planning and lock acquisition,
                # including a same-timestamp hit with the same block IDs.
                registry.begin('a', now=601)
                registry.hit('a', [claim(7), claim(8)], now=601)
                registry.finish('a', now=601)

            def __exit__(self, *_args):
                return False

        result = self.executor(lock=ReactivatingLock()).sweep(now=601)
        self.assertEqual(result['skipped'], 1)
        self.assertEqual(self.gpu_calls, [])
        self.assertEqual(self.registry.get('a').phase, 'gpu')
        self.assertEqual(self.registry.get('a').gpu_deadline, 1201)

    def test_recreated_session_invalidates_old_plan(self):
        self.seed()
        old_plan, = self.registry.expire(601)
        self.registry.forget('a')
        self.seed()
        self.assertFalse(self.registry.plan_is_current(old_plan))

    def test_cpu_plan_is_skipped_after_new_activity(self):
        self.seed(keys=('k1',))
        self.executor().sweep(now=601)
        registry = self.registry

        class ReactivatingLock:
            def __enter__(self):
                registry.begin('a', now=2401)
                registry.finish('a', now=2401)

            def __exit__(self, *_args):
                return False

        result = self.executor(lock=ReactivatingLock()).sweep(now=2401)
        self.assertEqual(result['skipped'], 1)
        self.assertEqual(self.cpu_calls, [])
        self.assertEqual(self.registry.get('a').phase, 'cpu')
        self.assertEqual(self.registry.get('a').cpu_deadline, 4201)
        self.assertEqual(self.executor().sweep(now=2402)['executed'], 0)

    def test_a_skipped_plan_does_not_enter_the_destructive_section(self):
        self.seed()
        self.active.add(7)
        lock = Recorder()
        executor = self.executor(lock=lock)
        executor.sweep(now=601)
        self.assertEqual(lock.entries, ['enter'])
        self.assertEqual(self.gpu_calls, [])

    def test_a_permanent_failure_blocks_the_record_instead_of_retrying(self):
        self.seed()
        self.fail_gpu = True
        self.gpu_error = MemoryError
        executor = self.executor()
        result = executor.sweep(now=601)
        self.assertEqual(result['permanent'], 1)
        self.assertEqual(result['failed'], 0)
        self.assertEqual(executor.stats()['permanent'], 1)
        record = self.registry.get('a')
        self.assertTrue(record.blocked)
        self.assertEqual(self.registry.stats()['blocked_records'], 1)
        self.assertEqual(executor.sweep(now=602)['planned'], 0)
        self.registry.rotate(1)
        self.assertIsNone(self.registry.get('a'))

    def test_a_blocked_record_never_produces_a_plan(self):
        self.seed()
        self.fail_gpu = True
        self.gpu_error = MemoryError
        self.executor().sweep(now=601)
        self.assertEqual(self.registry.expire(10_000), [])
        self.assertEqual(self.registry.expire(10_000, pressure=True), [])

    def test_permanent_exceptions_must_be_a_non_empty_tuple_of_classes(self):
        for value in ((), [], (object,), (1,), 'MemoryError'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.executor(permanent_exceptions=value)

    def test_counters_are_per_pass_and_cumulative_where_documented(self):
        self.seed()
        self.active.add(7)
        executor = self.executor()
        first = executor.sweep(now=601)
        self.assertEqual(first['skipped'], 1)
        self.active.clear()
        second = executor.sweep(now=601)
        self.assertEqual(second['skipped'], 0)
        self.assertEqual(second['executed'], 1)
        self.assertEqual(executor.stats()['skipped'], 1)
        self.assertEqual(executor.stats()['batches'], 2)

    def test_invalid_dependencies_are_rejected(self):
        with self.assertRaises(ValueError):
            SessionEvictionExecutor('registry', lambda ids: None, lambda keys: None, self.clock)
        with self.assertRaises(ValueError):
            SessionEvictionExecutor(self.registry, None, lambda keys: None, self.clock)
        with self.assertRaises(ValueError):
            SessionEvictionExecutor(self.registry, lambda ids: None, lambda keys: None, self.clock, is_active='no')
        with self.assertRaises(ValueError):
            SessionEvictionExecutor(self.registry, lambda ids: None, lambda keys: None, self.clock, lock=object())
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SessionEvictionExecutor(self.registry, lambda ids: None, lambda keys: None, self.clock,
                                        max_batch=value)
