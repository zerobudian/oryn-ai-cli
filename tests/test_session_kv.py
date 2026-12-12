import unittest

from budian.session_kv import BlockClaim, EvictionPlan, SessionKVRegistry


class Clock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now

    def set(self, value):
        self.now = value


def claim(block_id, generation=0):
    return BlockClaim(block_id=block_id, generation=generation)


class SessionKVRegistryTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.registry = SessionKVRegistry(self.clock)

    def test_gpu_eviction_does_not_happen_before_the_idle_deadline(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        self.assertEqual(self.registry.expire(599), [])
        plans = self.registry.expire(600)
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].layer, 'gpu')
        self.assertEqual(plans[0].block_ids, (1,))
        self.assertEqual(plans[0].generation, 0)

    def test_cpu_eviction_only_after_the_gpu_phase_completed(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0, keys=('k1',))
        self.registry.finish('a', now=0)
        gpu, = self.registry.expire(600)
        self.assertEqual(gpu.block_ids, (1,))
        self.assertEqual(gpu.keys, ())
        self.registry.complete(gpu, True, now=600)
        self.assertEqual(self.registry.get('a').phase, 'cpu')
        self.assertEqual(self.registry.expire(2399), [])
        cpu, = self.registry.expire(2400)
        self.assertEqual(cpu.layer, 'cpu')
        self.assertEqual(cpu.block_ids, ())
        self.assertEqual(cpu.keys, ('k1',))
        self.registry.complete(cpu, True, now=2400)
        self.assertEqual(self.registry.get('a').phase, 'expired')
        self.assertEqual(self.registry.expire(3600), [])

    def test_host_window_starts_at_actual_gpu_transition(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0, keys=('k1',))
        self.registry.finish('a', now=0)
        gpu, = self.registry.expire(800)
        self.registry.complete(gpu, True, now=800)
        self.assertEqual(self.registry.get('a').cpu_deadline, 2600)
        self.assertEqual(self.registry.expire(2599), [])
        self.assertEqual(self.registry.expire(2600)[0].layer, 'cpu')

    def test_stale_completion_does_not_change_reactivated_session(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        plan, = self.registry.expire(600)
        self.registry.begin('a', now=600)
        self.registry.finish('a', now=600)
        self.registry.complete(plan, True, now=600)
        self.assertEqual(self.registry.get('a').phase, 'gpu')
        self.assertEqual(self.registry.get('a').gpu_deadline, 1200)

    def test_a_hit_restarts_both_clocks(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        self.registry.begin('a', now=500)
        self.registry.hit('a', [claim(2)], now=500)
        self.registry.finish('a', now=500)
        self.assertEqual(self.registry.expire(1099), [])
        self.assertEqual(self.registry.expire(1100)[0].layer, 'gpu')
        record = self.registry.get('a')
        self.assertEqual(record.cpu_deadline, 2300)

    def test_active_requests_and_load_pins_protect_a_session(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.assertEqual(self.registry.expire(10_000), [])
        self.registry.finish('a', now=0)
        self.registry.pin('a')
        self.assertEqual(self.registry.expire(10_000), [])
        self.registry.unpin('a')
        self.assertEqual(len(self.registry.expire(10_000)), 1)

    def test_two_requests_in_one_session_keep_it_busy_until_the_last_finishes(self):
        self.registry.begin('a', now=0)
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        self.assertTrue(self.registry.get('a').busy)
        self.assertEqual(self.registry.expire(10_000), [])
        self.registry.finish('a', now=0)
        self.assertFalse(self.registry.get('a').busy)
        self.assertEqual(len(self.registry.expire(600)), 1)

    def test_claims_from_an_old_generation_are_never_acted_on(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1, generation=0)], now=0)
        self.registry.finish('a', now=0)
        self.registry.rotate(1)
        self.assertEqual(self.registry.expire(10_000), [])
        self.assertEqual(self.registry.stats()['records'], 0)

        self.registry.hit('a', [claim(2, generation=0)], now=0)
        self.assertEqual(self.registry.get('a').claims, {})
        self.assertEqual(self.registry.stats()['dropped_claims'], 1)

    def test_completing_the_same_plan_twice_is_idempotent(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        plan, = self.registry.expire(600)
        self.registry.complete(plan, True, now=600)
        self.registry.complete(plan, True, now=600)
        self.assertEqual(self.registry.stats()['gpu_evictions'], 1)
        self.assertEqual(self.registry.get('a').phase, 'cpu')

    def test_a_failed_eviction_stays_due_and_is_counted(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        plan, = self.registry.expire(600)
        self.registry.complete(plan, False, now=600)
        record = self.registry.get('a')
        self.assertEqual(record.phase, 'gpu')
        self.assertEqual(record.fail_count, 1)
        self.assertEqual(record.gpu_deadline, 600)
        self.assertEqual(self.registry.stats()['failed_evictions'], 1)
        again, = self.registry.expire(601)
        self.assertEqual(again.digest, plan.digest)
        self.registry.complete(again, True, now=601)
        self.assertEqual(record.fail_count, 0)
        self.assertEqual(record.phase, 'cpu')

    def test_a_completed_plan_from_an_old_generation_is_ignored(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        plan, = self.registry.expire(600)
        self.registry.rotate(1)
        self.registry.complete(plan, True, now=600)
        self.assertEqual(self.registry.stats()['gpu_evictions'], 0)

    def test_pressure_releases_the_oldest_safe_session_first(self):
        for name, offset in (('old', 0), ('new', 50)):
            self.registry.begin(name, now=offset)
            self.registry.hit(name, [claim(offset)], now=offset)
            self.registry.finish(name, now=offset)
        self.clock.set(100)
        plans = self.registry.expire(100, pressure=True)
        self.assertEqual([plan.digest for plan in plans], ['old', 'new'])
        self.assertTrue(all(plan.reason == 'pressure' for plan in plans))

    def test_busy_sessions_are_skipped_under_pressure(self):
        self.registry.begin('busy', now=0)
        self.registry.hit('busy', [claim(1)], now=0)
        self.registry.begin('idle', now=0)
        self.registry.hit('idle', [claim(2)], now=0)
        self.registry.finish('idle', now=0)
        plans = self.registry.expire(100, pressure=True)
        self.assertEqual([plan.digest for plan in plans], ['idle'])

    def test_the_registry_is_bounded_by_evicting_the_oldest_session(self):
        registry = SessionKVRegistry(self.clock, limit=2)
        for name, offset in (('a', 0), ('b', 10), ('c', 20)):
            registry.begin(name, now=offset)
            registry.hit(name, [claim(offset)], now=offset)
            registry.finish(name, now=offset)
        plans = registry.expire(30)
        self.assertEqual({plan.digest for plan in plans}, {'a'})
        self.assertEqual(plans[0].reason, 'overflow')

    def test_an_expired_session_restarts_on_the_next_request(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0, keys=('k1',))
        self.registry.finish('a', now=0)
        gpu, = self.registry.expire(600)
        self.registry.complete(gpu, True, now=600)
        cpu, = self.registry.expire(2400)
        self.registry.complete(cpu, True, now=2400)
        self.assertEqual(self.registry.get('a').phase, 'expired')
        record = self.registry.begin('a', now=2500)
        self.assertEqual(record.phase, 'gpu')
        self.assertEqual(record.claims, {})
        self.assertEqual(record.gpu_deadline, 3100)

    def test_an_empty_gpu_phase_moves_to_cpu_without_an_eviction(self):
        self.registry.begin('a', now=0)
        self.registry.finish('a', now=0)
        self.assertEqual(self.registry.expire(600), [])
        self.assertEqual(self.registry.get('a').phase, 'cpu')
        self.assertEqual(self.registry.stats()['gpu_evictions'], 0)

    def test_a_cpu_phase_without_offload_keys_expires_without_an_eviction(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        gpu, = self.registry.expire(600)
        self.registry.complete(gpu, True, now=600)
        self.assertEqual(self.registry.expire(2400), [])
        self.assertEqual(self.registry.get('a').phase, 'expired')
        self.assertEqual(self.registry.stats()['cpu_evictions'], 0)

    def test_offload_keys_accept_connector_bytes_and_reject_empty_values(self):
        self.registry.begin('a', now=0)
        record = self.registry.hit('a', now=0, keys=(b'\x00\x01', 'k', 3))
        self.assertEqual(tuple(record.offload_keys), (b'\x00\x01', 'k', 3))
        for keys in (('',), (b'',), (True,), (None,), (['nested'],)):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                self.registry.hit('a', now=0, keys=keys)

    def test_blocked_records_do_not_count_towards_the_overflow_limit(self):
        registry = SessionKVRegistry(self.clock, limit=1)
        registry.begin('blocked', now=0)
        registry.hit('blocked', [claim(1)], now=0)
        registry.finish('blocked', now=0)
        plan, = registry.expire(600)
        registry.complete(plan, False, now=600, retryable=False)
        self.assertEqual(registry._blocked, 1)
        registry.begin('live', now=601)
        registry.hit('live', [claim(2)], now=601)
        registry.finish('live', now=601)
        self.assertEqual(registry.expire(601), [])
        registry.rotate(1)
        self.assertEqual(registry._blocked, 0)
        self.assertEqual(registry.stats()['records'], 0)

    def test_stats_report_live_and_total_blocked_records(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        plan, = self.registry.expire(600)
        self.registry.complete(plan, False, now=600, retryable=False)
        self.assertEqual(self.registry.stats()['blocked_records'], 1)
        self.assertEqual(self.registry.stats()['blocked_total'], 1)
        self.registry.rotate(1)
        self.assertEqual(self.registry.stats()['blocked_records'], 0)
        self.assertEqual(self.registry.stats()['blocked_total'], 1)

    def test_forget_releases_blocked_and_expired_bookkeeping(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        plan, = self.registry.expire(600)
        self.registry.complete(plan, False, now=600, retryable=False)
        self.assertEqual(self.registry._blocked, 1)
        self.registry.forget('a')
        self.assertEqual(self.registry._blocked, 0)
        self.assertEqual(self.registry.stats()['blocked_records'], 0)
        self.assertEqual(self.registry.stats()['blocked_total'], 1)
        self.assertIsNone(self.registry.get('a'))

    def test_expired_records_are_pruned_on_the_next_sweep(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        gpu, = self.registry.expire(600)
        self.registry.complete(gpu, True, now=600)
        self.assertEqual(self.registry.expire(2400), [])
        self.assertEqual(self.registry.get('a').phase, 'expired')
        self.assertEqual(self.registry.expire(2401), [])
        self.assertEqual(self.registry.stats()['records'], 0)
        self.assertEqual(self.registry.begin('a', now=2402).phase, 'gpu')

    def test_unpin_restarts_the_gpu_idle_clock(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        self.registry.pin('a')
        self.registry.unpin('a', now=100)
        self.assertEqual(self.registry.expire(699), [])
        self.assertEqual(self.registry.expire(700)[0].layer, 'gpu')

    def test_stats_never_expose_claims_or_deadlines(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        self.registry.finish('a', now=0)
        self.registry.expire(600)
        payload = repr(self.registry.stats())
        self.assertNotIn('deadline', payload)
        self.assertEqual(set(self.registry.stats()) - {'records', 'busy_records', 'phases'},
                         {'gpu_evictions', 'cpu_evictions', 'failed_evictions',
                          'blocked_records', 'blocked_total', 'dropped_claims'})

    def test_invalid_configuration_and_inputs_are_rejected(self):
        for kwargs in ({'gpu_seconds': 0}, {'gpu_seconds': True}, {'host_seconds': 100, 'gpu_seconds': 600},
                       {'gpu_seconds': 7200}, {'limit': 0}, {'limit': True}, {'generation': -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SessionKVRegistry(self.clock, **kwargs)
        with self.assertRaises(ValueError):
            self.registry.begin('', now=0)
        with self.assertRaises(ValueError):
            self.registry.begin('a' * 257, now=0)
        with self.assertRaises(ValueError):
            self.registry.begin('a', now=float('nan'))
        with self.assertRaises(ValueError):
            claim(-1)
        with self.assertRaises(ValueError):
            claim(1, generation=-1)
        with self.assertRaises(ValueError):
            self.registry.complete('not-a-plan', True)
        with self.assertRaises(ValueError):
            self.registry.rotate(0)

    def test_shorter_host_cycle_than_gpu_cycle_is_rejected(self):
        with self.assertRaises(ValueError):
            SessionKVRegistry(Clock(), gpu_seconds=600, host_seconds=300)

    def test_default_bounds_match_the_documented_policy(self):
        registry = SessionKVRegistry(Clock())
        registry.begin('a', now=0)
        registry.hit('a', [claim(1)], now=0)
        registry.finish('a', now=0)
        self.assertEqual(registry.get('a').gpu_deadline, 600)
        self.assertEqual(registry.get('a').cpu_deadline, 1800)


    def test_note_activity_restarts_clocks_without_touching_ownership(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0, keys=(b'k1',))
        self.registry.finish('a', now=0)
        record = self.registry.note_activity('a', now=100)
        self.assertEqual(list(record.claims), [1])
        self.assertEqual(tuple(record.offload_keys), (b'k1',))
        self.assertEqual(record.gpu_deadline, 700)
        self.assertEqual(record.cpu_deadline, 1900)
        self.assertEqual(record.fail_count, 0)

    def test_hit_merges_ownership_from_concurrent_requests(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0, keys=(b'k1',))
        self.registry.hit('a', [claim(2)], now=0, keys=(b'k2', b'k1'))
        record = self.registry.get('a')
        self.assertEqual(sorted(record.claims), [1, 2])
        self.assertEqual(tuple(record.offload_keys), (b'k1', b'k2'))

    def test_note_activity_ignores_an_unknown_session(self):
        self.assertIsNone(self.registry.note_activity('missing', now=0))

    def test_touch_merges_ownership_and_restarts_both_clocks(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0, keys=('k1',))
        self.registry.finish('a', now=0)
        record = self.registry.touch('a', [claim(2)], now=500, keys=('k2', 'k1'))
        self.assertEqual(sorted(record.claims), [1, 2])
        self.assertEqual(tuple(record.offload_keys), ('k1', 'k2'))
        self.assertEqual(record.gpu_deadline, 1100)
        self.assertEqual(record.cpu_deadline, 2300)

    def test_touch_drops_an_old_generation_claim_and_keeps_existing_ones(self):
        self.registry.begin('a', now=0)
        self.registry.hit('a', [claim(1)], now=0)
        record = self.registry.touch('a', [claim(9, generation=5)], now=1)
        self.assertEqual(sorted(record.claims), [1])
        self.assertEqual(self.registry.stats()['dropped_claims'], 1)

    def test_touch_ignores_an_unknown_session(self):
        self.assertIsNone(self.registry.touch('missing', [claim(1)], now=0))

    def test_touch_validation_matches_hit(self):
        self.registry.begin('a', now=0)
        with self.assertRaises(ValueError):
            self.registry.touch('a', now=float('inf'))
        with self.assertRaises(ValueError):
            self.registry.touch('a', keys=('',), now=0)


class EvictionPlanTests(unittest.TestCase):
    def test_plans_are_immutable_values(self):
        plan = EvictionPlan(digest='a', layer='gpu', generation=1, block_ids=(2, 3))
        with self.assertRaises(AttributeError):
            plan.layer = 'cpu'
        self.assertEqual(plan.block_ids, (2, 3))
