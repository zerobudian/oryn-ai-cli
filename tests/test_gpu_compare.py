import unittest

from tools.gpu_compare import compare


def run(hashes, output_tps=10.0, ttft=2.0, concurrency=1):
    return {
        'input_tokens_target': 8192, 'output_tokens': 512, 'concurrency': concurrency,
        'output_tokens_per_second': output_tps, 'total_tokens_per_second': output_tps * 10,
        'ttft_p50_seconds': ttft, 'ttft_p99_seconds': ttft * 2, 'wall_seconds': 10,
        'ok': len(hashes), 'requests': len(hashes),
        'outputs': [{'index': index, 'sha256': digest, 'chars': 10}
                    for index, digest in enumerate(hashes)],
    }


class CompareTests(unittest.TestCase):
    def test_identical_greedy_outputs_and_ratios(self):
        result = compare(run(['aa', 'bb'], output_tps=20.0, ttft=1.0),
                         run(['aa', 'bb'], output_tps=10.0, ttft=2.0))
        self.assertEqual(result['paired_requests'], 2)
        self.assertTrue(result['identical_outputs'])
        self.assertEqual(result['mismatched_indexes'], [])
        self.assertEqual(result['output_tps_ratio_on_over_off'], 2.0)
        self.assertEqual(result['ttft_ratio_off_over_on'], 2.0)

    def test_hash_mismatch_is_reported_not_hidden(self):
        result = compare(run(['aa', 'bb']), run(['aa', 'cc']))
        self.assertFalse(result['identical_outputs'])
        self.assertEqual(result['mismatched_indexes'], [1])

    def test_missing_outputs_are_not_treated_as_equal(self):
        result = compare(run([]), run([]))
        self.assertEqual(result['paired_requests'], 0)
        self.assertFalse(result['identical_outputs'])

    def test_mismatched_targets_are_rejected(self):
        other = run(['aa'])
        other['concurrency'] = 8
        with self.assertRaises(ValueError):
            compare(run(['aa']), other)

    def test_zero_denominators_return_none(self):
        result = compare(run(['aa'], output_tps=0.0, ttft=0.0),
                         run(['aa'], output_tps=0.0, ttft=0.0))
        self.assertIsNone(result['output_tps_ratio_on_over_off'])
        self.assertIsNone(result['ttft_ratio_off_over_on'])


if __name__ == '__main__':
    unittest.main()
