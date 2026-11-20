from dataclasses import replace
import unittest
from unittest.mock import patch

from budian.admission import Admission
from budian.config import Config
from budian.host_kv import gpu_utilization, runtime_pressure, GIB
from budian.modes import gpu_target, host_reserve


class ModeTests(unittest.TestCase):
    def test_removed_openjev_is_not_silently_replaced(self):
        with self.assertRaisesRegex(ValueError, 'OpenJEV has been removed'):
            Config(retention='data_retention', safety_backend='openjev_06').validate()

    def test_modes_resources_and_explicit_overrides(self):
        standard = Config().validate()
        ultra = Config(serving_mode='ultra').validate()
        self.assertEqual((gpu_target(standard), host_reserve(standard)), (.85, 8))
        self.assertEqual((gpu_target(ultra), host_reserve(ultra)), (.92, 4))
        explicit = replace(ultra, gpu_memory_utilization=.8, host_ram_reserve_gib=12)
        self.assertEqual((gpu_target(explicit), host_reserve(explicit)), (.8, 12))
        for mode in ('standard','ultra'):
            c = Config(serving_mode=mode, gpu_memory_utilization=.99)
            self.assertEqual(gpu_utilization(c,[{'total_mib':32768,'free_mib':32768}]),30/32)
        with self.assertRaises(ValueError):
            Config(serving_mode='ultra',safety_backend='decider_08').validate()

    def test_ceiling_and_manual_disable(self):
        for mode, ceiling in (('standard',24),('ultra',32)):
            c=Config(serving_mode=mode,max_num_seqs=32)
            a=Admission(c,0)
            self.assertEqual(a.snapshot(0)['hard_concurrency_limit'],ceiling)
            self.assertEqual(a.snapshot(0)['engine_hard_concurrency_limit'],32)
            self.assertEqual(Admission(replace(c,adaptive_admission=False),0).limit,32)
            self.assertEqual(Admission(replace(c,admission_max_concurrency=20),0).limit,20)

    def test_workload_uses_real_requests_not_configured_cap_or_n(self):
        a=Admission(Config(serving_mode='ultra',max_num_seqs=32),0)
        self.assertEqual(a.workload(),'idle')
        first=a.enqueue(2,100,10,False,0)
        a.start(first,0)
        self.assertEqual(a.snapshot(0)['active_requests'],1)
        self.assertEqual(a.workload(),'latency')
        other=a.enqueue(1,100,10,False,1)
        self.assertEqual(a.workload(),'throughput')
        a.cancel_wait(other)
        self.assertEqual(a.workload(),'latency')
        a.finish(first,2)
        self.assertEqual(a.workload(),'idle')

    def test_ultra_recovers_faster_only_with_fresh_headroom_and_backlog(self):
        a=Admission(Config(serving_mode='ultra',max_num_seqs=32),0)
        a.observe({'kv_cache_usage_perc':.96},5)
        self.assertEqual(a.limit,16)
        for i in range(3):a.enqueue(1,100,10,False,6)
        a.observe({'kv_cache_usage_perc':.2},10)
        self.assertEqual(a.limit,16)
        a.observe({'kv_cache_usage_perc':.2},15)
        self.assertEqual(a.limit,19)
        a.refresh(100)
        self.assertEqual(a.limit,19)
        self.assertEqual(a.reason,'telemetry_stale_hold')

    def test_single_slow_request_does_not_shrink_future_capacity(self):
        a=Admission(Config(serving_mode='ultra',max_num_seqs=32),0)
        a.samples=3
        ticket=a.enqueue(1,100,10,False,0);a.start(ticket,0)
        a.first_token(10,10)
        self.assertEqual(a.limit,32)
        a.enqueue(1,100,10,False,11)
        a.first_token(10,15)
        self.assertEqual(a.limit,31)

    def test_same_limits_choose_different_recovery_steps_under_identical_load(self):
        observed = {}
        for mode in ('standard', 'ultra'):
            admission = Admission(Config(serving_mode=mode, max_num_seqs=32, admission_max_concurrency=32), 0)
            admission.observe({'kv_cache_usage_perc': .96}, 5)
            for _ in range(3):
                admission.enqueue(1, 100, 10, False, 6)
            for time in (10, 15):
                admission.observe({'kv_cache_usage_perc': .2}, time)
            snapshot = admission.snapshot(15)
            observed[mode] = (snapshot['concurrency_limit'], snapshot['admission_recovery'])
        self.assertEqual(observed['standard'], (16, {'healthy_windows': 3, 'max_slots_per_step': 1}))
        self.assertEqual(observed['ultra'], (19, {'healthy_windows': 2, 'max_slots_per_step': 4}))

    def test_ultra_reserve_guard_does_not_misread_its_own_preallocation(self):
        memory={'total_bytes':90*GIB,'available_bytes':6*GIB,'shm_free_bytes':20*GIB}
        with patch('budian.host_kv.memory_snapshot',return_value=memory), patch.dict('os.environ',{},clear=True), patch('budian.host_kv.subprocess.run') as run:
            run.return_value.stdout='0, GPU-test-0, 49152, 3932\n'
            self.assertTrue(runtime_pressure(Config()))
            self.assertFalse(runtime_pressure(Config(serving_mode='ultra')))
            run.return_value.stdout='0, GPU-test-0, 49152, 1024\n'
            self.assertTrue(runtime_pressure(Config(serving_mode='ultra')))
