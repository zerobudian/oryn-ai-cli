import unittest

from tools.gpu_session_kv_check import check, parse_metrics


BEFORE = '''# HELP vllm:kv_offload_store_bytes_total bytes
vllm:kv_offload_store_bytes_total{engine="0"} 100
vllm:kv_offload_load_bytes_total{engine="0"} 50
vllm:kv_offload_allocation_failure_total 0
'''
AFTER = '''# HELP vllm:kv_offload_store_bytes_total bytes
vllm:kv_offload_store_bytes_total{engine="0"} 900
vllm:kv_offload_load_bytes_total{engine="0"} 250
vllm:kv_offload_allocation_failure_total 0
'''
LOG = "Loading out-of-tree offloading spec 'SessionKVOffloadingSpec' from 'budian.session_kv_spec'"


class SessionKvCheckTests(unittest.TestCase):
    def test_parser_sums_label_sets_and_ignores_comments(self):
        metrics = parse_metrics('''# comment
vllm:kv_offload_store_bytes_total{a="1"} 10
vllm:kv_offload_store_bytes_total{a="2"} 5.5
broken line
''')
        self.assertEqual(metrics['vllm:kv_offload_store_bytes_total'], 15.5)
        self.assertNotIn('# comment', metrics)

    def test_store_and_load_deltas_with_the_spec_loaded_are_ok(self):
        result = check(BEFORE, AFTER, LOG)
        self.assertEqual(result['store_bytes'], 800)
        self.assertEqual(result['load_bytes'], 200)
        self.assertTrue(result['d2h_observed'])
        self.assertTrue(result['h2d_observed'])
        self.assertTrue(result['ok'])

    def test_spec_loaded_without_movement_is_not_evidence(self):
        result = check(BEFORE, BEFORE, LOG)
        self.assertTrue(result['spec_loaded'])
        self.assertFalse(result['d2h_observed'])
        self.assertFalse(result['ok'])

    def test_movement_without_the_spec_line_is_not_ok(self):
        self.assertFalse(check(BEFORE, AFTER, '')['ok'])

    def test_allocation_failures_invalidate_the_result(self):
        after = AFTER + 'vllm:kv_offload_allocation_failure_total 2\n'
        result = check(BEFORE, after, LOG)
        self.assertEqual(result['allocation_failures'], 2)
        self.assertFalse(result['ok'])


if __name__ == '__main__':
    unittest.main()
