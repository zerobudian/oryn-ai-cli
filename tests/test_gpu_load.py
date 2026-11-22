import unittest

from tools.gpu_load import exact_prompt, percentile, prompt_for, summarize


class FakeTokenizer:
    """One token per character, so exactness is easy to observe."""

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))

    def decode(self, ids, skip_special_tokens=True):
        return 'x' * len(ids)


class LoadToolTests(unittest.TestCase):
    def test_exact_prompt_round_trips_to_the_requested_length(self):
        tokenizer = FakeTokenizer()
        for target in (1, 37, 777, 8192):
            with self.subTest(target=target):
                text = exact_prompt(tokenizer, target)
                self.assertEqual(len(tokenizer.encode(text)), target)
        for value in (0, -1, True, 1.5, 'x'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                exact_prompt(tokenizer, value)

    def test_prompt_scales_with_requested_tokens(self):
        self.assertEqual(len(prompt_for(100)), 400)
        self.assertEqual(len(prompt_for(1)), 4)
        for value in (0, -1, True, 1.5, 'x'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                prompt_for(value)

    def test_percentile_interpolates_and_handles_empty(self):
        self.assertIsNone(percentile([], .5))
        self.assertEqual(percentile([1, 2, 3], 0), 1)
        self.assertEqual(percentile([1, 2, 3], 1), 3)
        self.assertEqual(percentile([1, 2, 3], .5), 2)
        self.assertAlmostEqual(percentile([0, 10], .25), 2.5)

    def test_summary_classifies_success_rate_limits_and_transport_errors(self):
        records = [
            {'status': 200, 'ttft': 1.0, 'started': 0, 'ended': 4, 'prompt_tokens': 100,
             'completion_tokens': 40, 'finish_reason': 'stop'},
            {'status': 200, 'ttft': 3.0, 'started': 0, 'ended': 4, 'prompt_tokens': 100,
             'completion_tokens': 40, 'finish_reason': 'stop'},
            {'status': 429, 'started': 0, 'ended': 1, 'error': 'rate_limit'},
            {'status': -1, 'started': 0, 'ended': 1, 'error': 'ReadTimeout'},
        ]
        summary = summarize(records)
        self.assertEqual(summary['requests'], 4)
        self.assertEqual(summary['ok'], 2)
        self.assertEqual(summary['statuses'], {'200': 2, '429': 1, '-1': 1})
        self.assertEqual(summary['ttft_p50_seconds'], 2.0)
        self.assertEqual(summary['output_tokens_per_second'], 20.0)
        self.assertEqual(summary['total_tokens_per_second'], 70.0)
        self.assertEqual(summary['finish_reasons'], {'stop': 2})
        self.assertIn('rate_limit', summary['errors'])

    def test_output_hashes_are_recorded_per_request_for_pairing(self):
        records = [
            {'status': 200, 'ttft': 1.0, 'started': 0, 'ended': 1, 'prompt_tokens': 10,
             'completion_tokens': 5, 'finish_reason': 'stop', 'output_sha256': 'aa',
             'output_chars': 5, 'index': 1},
            {'status': 200, 'ttft': 1.0, 'started': 0, 'ended': 1, 'prompt_tokens': 10,
             'completion_tokens': 5, 'finish_reason': 'stop', 'output_sha256': 'aa',
             'output_chars': 5, 'index': 0},
        ]
        summary = summarize(records)
        self.assertEqual(summary['unique_output_hashes'], 1)
        self.assertEqual([row['index'] for row in summary['outputs']], [0, 1])
        self.assertEqual(summary['outputs'][0]['sha256'], 'aa')

    def test_no_successes_reports_unknown_rates(self):
        summary = summarize([{'status': 429, 'started': 0, 'ended': 1, 'error': 'busy'}])
        self.assertEqual(summary['ok'], 0)
        self.assertIsNone(summary['output_tokens_per_second'])
        self.assertIsNone(summary['ttft_p50_seconds'])
