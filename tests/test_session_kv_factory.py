import threading
import unittest
from types import SimpleNamespace

from budian.session_kv_factory import build_session_manager


class Clock:
    def __call__(self):
        return 0.0


class FakeNative:
    def __init__(self):
        self.lock = threading.Lock()

    def on_new_request(self, context):
        return None

    def lookup(self, key, context):
        return SimpleNamespace(name='MISS')

    def touch(self, keys, context):
        return None

    def prepare_load(self, keys, context):
        return None

    def complete_load(self, keys, context):
        return None

    def prepare_store(self, keys, context):
        return None

    def complete_store(self, keys, context):
        return None

    def on_request_finished(self, context):
        return None

    def on_schedule_end(self, context):
        return None


class FactoryTests(unittest.TestCase):
    def setUp(self):
        self.native = FakeNative()
        self.clock = Clock()

    def test_observe_is_the_default_and_needs_no_evictors(self):
        manager = build_session_manager(self.native, {}, self.clock)
        self.assertEqual(manager.mode, 'observe')
        self.assertEqual(manager.registry._gpu_seconds, 600)
        self.assertEqual(manager.registry._host_seconds, 1800)
        self.assertEqual(manager.stats()['observed_plans'], 0)

    def test_enforce_requires_both_evictors(self):
        with self.assertRaisesRegex(ValueError, 'enforce mode requires'):
            build_session_manager(self.native, {'session_kv_mode': 'enforce'}, self.clock)
        with self.assertRaisesRegex(ValueError, 'enforce mode requires'):
            build_session_manager(self.native, {'session_kv_mode': 'enforce'}, self.clock,
                                  evict_gpu=lambda ids: None)
        manager = build_session_manager(self.native, {'session_kv_mode': 'enforce'}, self.clock,
                                        evict_gpu=lambda ids: None, drop_cpu=lambda keys: None)
        self.assertEqual(manager.mode, 'enforce')

    def test_custom_cycles_and_buffer_limit_reach_the_components(self):
        manager = build_session_manager(self.native, {
            'session_kv_mode': 'observe', 'gpu_cycle_seconds': 120,
            'host_cycle_seconds': 240, 'key_buffer_limit': 8,
            'request_max_age_seconds': 30}, self.clock)
        self.assertEqual(manager.registry._gpu_seconds, 120)
        self.assertEqual(manager.registry._host_seconds, 240)
        self.assertEqual(manager._buffer_limit, 8)
        self.assertEqual(manager._max_age, 30)

    def test_invalid_configuration_is_rejected(self):
        cases = [
            ({'session_kv_mode': 'on'}, 'session_kv_mode'),
            ({'gpu_cycle_seconds': 0}, 'cycle seconds'),
            ({'gpu_cycle_seconds': 7200}, 'cycle seconds'),
            ({'gpu_cycle_seconds': 600, 'host_cycle_seconds': 300}, 'host cycle'),
            ({'request_max_age_seconds': -1}, 'request_max_age_seconds'),
            ({'key_buffer_limit': 0}, 'key_buffer_limit'),
            ({'key_buffer_limit': True}, 'key_buffer_limit'),
        ]
        for extra, message in cases:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
                build_session_manager(self.native, extra, self.clock)
        with self.assertRaises(ValueError):
            build_session_manager(self.native, [], self.clock)
