import threading
import unittest
from types import SimpleNamespace

from budian.session_kv_factory import build_session_manager, resolve_skip_groups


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


class FakeStepNative:
    """Minimal manager with the vLLM 1c6a23c step protocol; it has no touch()."""

    def __init__(self):
        import threading
        self.lock = threading.Lock()

    def on_new_request(self, context):
        return None

    def lookup(self, key, context):
        return SimpleNamespace(name='MISS')

    def commit_hits(self, keys, context):
        return None

    def prepare_load(self, keys, context):
        return None

    def prepare_store(self, keys, context, *, trigger):
        return None

    def complete_store(self, keys, context, *, trigger, success=True):
        return None

    def on_request_finished(self, context):
        return None

    def on_schedule_end(self, context):
        return None

    def on_step_end(self, context):
        return None


class SkipGroupTests(unittest.TestCase):
    def setUp(self):
        self.native = FakeNative()
        self.clock = Clock()

    def test_auto_detection_marks_one_state_chunk_groups(self):
        groups = [
            SimpleNamespace(group_id=0, sliding_window_size_in_chunks=None),  # full attention
            SimpleNamespace(group_id=1, sliding_window_size_in_chunks=1),     # GDN recurrent state
            SimpleNamespace(group_id=2, sliding_window_size_in_chunks=1),     # PLE short_conv state
            SimpleNamespace(group_id=3, sliding_window_size_in_chunks=8),     # sliding window
        ]
        self.assertEqual(resolve_skip_groups({}, groups), (1, 2))
        self.assertEqual(resolve_skip_groups({'session_kv_skip_groups': (3, 1)}, groups), (1, 3))
        self.assertEqual(resolve_skip_groups({'session_kv_skip_groups': []}, groups), ())
        self.assertEqual(resolve_skip_groups({}, ()), ())

    def test_invalid_explicit_skip_groups_are_rejected(self):
        for value in (1, '1', (0, -1), (True,), [0, 1.5]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_skip_groups({'session_kv_skip_groups': value})

    def test_skip_groups_reach_the_manager(self):
        manager = build_session_manager(self.native, {}, self.clock, skip_groups=(1,))
        self.assertEqual(manager.skip_groups, (1,))
        self.assertIn('skipped_group_keys', manager.stats())
        with self.assertRaises(ValueError):
            build_session_manager(self.native, {}, self.clock, skip_groups=(-1,))

    def test_a_step_protocol_native_without_touch_builds(self):
        manager = build_session_manager(FakeStepNative(), {}, self.clock)
        self.assertEqual(manager.protocol, 'step')
        self.assertEqual(manager.mode, 'observe')
