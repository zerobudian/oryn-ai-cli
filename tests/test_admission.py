import unittest

from budian.admission import Admission, AdmissionError, metric_values
from budian.config import Config
from budian.request_budget import StreamTiming, SSEGate, estimated_prompt


class AdmissionTests(unittest.TestCase):
    def test_pressure_recovery_and_stale_metrics_do_not_oscillate(self):
        c = Config(max_num_seqs=8)
        a = Admission(c, 0)
        a.observe({'kv_cache_usage_perc': .96}, 5)
        self.assertEqual(a.limit, 4)
        a.observe({'kv_cache_usage_perc': .95}, 6)
        self.assertEqual(a.limit, 4)
        a.observe({'kv_cache_usage_perc': .96}, 10)
        self.assertEqual(a.limit, 2)
        a.refresh(40)
        self.assertEqual(a.limit, 2)
        self.assertEqual(a.reason, 'telemetry_stale_hold')
        for now in (41, 46, 51):
            a.observe({'kv_cache_usage_perc': .4}, now)
        self.assertEqual(a.limit, 3)
        self.assertEqual(a.reason, 'sustained_headroom')

    def test_saturated_queue_rechecks_after_release_and_cancellation(self):
        gate = Admission(Config(max_num_seqs=1, admission_queue_size=2), 0)
        running = gate.enqueue(1, 100, 10, False, 0)
        self.assertTrue(gate.start(running, 0))
        oldest = gate.enqueue(1, 100, 10, False, 1)
        newer = gate.enqueue(1, 20, 1, False, 2)
        with self.assertRaisesRegex(AdmissionError, 'admission_queue_full'):
            gate.enqueue(1, 10, 1, False, 3)
        self.assertEqual(gate.waiting, [oldest, newer])
        self.assertIsNone(gate.choose(30))
        gate.cancel_wait(oldest)
        self.assertIsNone(gate.choose(31))
        gate.finish(running, 32)
        self.assertTrue(gate.start(newer, 32))

    def test_queue_aging_reserves_capacity_for_large_n(self):
        a = Admission(Config(max_num_seqs=4), 0)
        run = a.enqueue(3, 100, 10, False, 0)
        self.assertTrue(a.start(run, 0))
        large = a.enqueue(4, 200, 20, False, 1)
        small = a.enqueue(1, 30, 1, False, 2)
        self.assertTrue(a.start(small, 2))
        a.finish(small, 3)
        newer = a.enqueue(1, 30, 1, False, 12)
        self.assertFalse(a.start(newer, 12))
        a.finish(run, 13)
        self.assertTrue(a.start(large, 13))
        self.assertEqual(a.active, 4)
        self.assertTrue(a.finish(large, 20))
        self.assertFalse(a.finish(large, 21))
        self.assertEqual(a.reserved_tokens, 0)

    def test_long_request_runs_alone_after_dynamic_shrink_without_truncation(self):
        a = Admission(Config(max_num_seqs=4, max_model_len=131072), 0)
        for now in (5, 10):
            a.observe({'kv_cache_usage_perc': .95}, now)
        t = a.enqueue(4, 131072 * 4, 130000, False, 11)
        self.assertFalse(a.can_start(t, 11))  # Current high pressure cannot be bypassed by n.
        a.observe({'kv_cache_usage_perc': .3}, 11)
        self.assertTrue(a.start(t, 11))
        self.assertEqual(t.tokens, 524288)
        self.assertEqual(a.active, 4)
        second = a.enqueue(1, 131072, 130000, False, 12)
        self.assertFalse(a.start(second, 12))
        a.finish(t, 13)
        self.assertTrue(a.start(second, 13))

    def test_bounded_queue_retry_hint_and_over_budget(self):
        a = Admission(Config(max_num_seqs=1, admission_queue_size=1, admission_token_budget=100), 0)
        t = a.enqueue(1, 50, 5, True, 0)
        a.start(t, 0)
        waiting = a.enqueue(1, 50, 5, True, 1)
        with self.assertRaisesRegex(AdmissionError, 'admission_queue_full'):
            a.enqueue(1, 50, 5, True, 2)
        a.cancel_wait(waiting)
        a.finish(t, 12)
        self.assertEqual(a.retry_after(), 12)
        with self.assertRaisesRegex(AdmissionError, 'request_exceeds_admission_budget'):
            a.enqueue(1, 101, 100, False, 13)
        self.assertLessEqual(a.retry_after(), 60)

    def test_metrics_and_mtp_do_not_claim_speedup_or_hot_switch(self):
        a = Admission(Config(), 0)
        values = metric_values('vllm:kv_cache_usage_perc{engine="0"} 0.4\n'
                               'vllm:kv_cache_usage_perc{engine="1"} 0.7\n'
                               'vllm:num_requests_running NaN\nvllm:num_requests_waiting -1\n'
                               'vllm:gpu_cache_usage_perc 99\n')
        self.assertEqual(values, {'kv_cache_usage_perc': .7})
        a.observe({'spec_decode_num_draft_tokens_total': 100, 'spec_decode_num_accepted_tokens_total': 70}, 1)
        a.observe({'spec_decode_num_draft_tokens_total': 200, 'spec_decode_num_accepted_tokens_total': 150}, 2)
        self.assertEqual(a.mtp['acceptance_ratio'], .8)
        self.assertFalse(a.mtp['runtime_hot_tuning'])
        self.assertNotIn('speedup', a.mtp)

    def test_mtp_metrics_never_mix_multiple_or_mismatched_engine_series(self):
        draft = 'vllm:spec_decode_num_draft_tokens_total'
        accepted = 'vllm:spec_decode_num_accepted_tokens_total'
        values = metric_values(f'{draft}{{engine="0"}} 100\n{accepted}{{engine="0"}} 60\n')
        self.assertEqual(values['spec_decode_num_draft_tokens_total'], 100)
        self.assertEqual(values['spec_decode_num_accepted_tokens_total'], 60)
        for text in (f'{draft}{{engine="0"}} 100\n{accepted}{{engine="1"}} 60\n',
                     f'{draft}{{engine="0"}} 100\n{draft}{{engine="1"}} 200\n{accepted}{{engine="0"}} 60\n',
                     f'{draft}{{engine="0"}} 100\n{draft}{{engine="1"}} NaN\n{accepted}{{engine="0"}} 60\n',
                     f'{draft}{{engine="0"}} 100\n'):
            parsed = metric_values(text)
            self.assertNotIn('spec_decode_num_draft_tokens_total', parsed)
            self.assertNotIn('spec_decode_num_accepted_tokens_total', parsed)

    def test_mtp_engine_change_restarts_baseline_even_when_counters_increase(self):
        controller = Admission(Config(adaptive_admission=False), 0)
        def scrape(index, draft, accepted):
            return metric_values(
                f'vllm:spec_decode_num_draft_tokens_total{{engine="{index}"}} {draft}\n'
                f'vllm:spec_decode_num_accepted_tokens_total{{engine="{index}"}} {accepted}\n')
        controller.observe(scrape(0, 100, 50), 1)
        controller.observe(scrape(0, 200, 100), 2)
        self.assertEqual(controller.mtp['acceptance_ratio'], .5)
        controller.observe(scrape(1, 300, 200), 3)
        self.assertEqual(controller.mtp['status'], 'insufficient_data')
        controller.observe(scrape(1, 400, 250), 4)
        self.assertEqual(controller.mtp['acceptance_ratio'], .5)
        controller.observe(scrape(1, 500, 300), 100)
        self.assertEqual(controller.mtp['status'], 'insufficient_data')
        controller.observe(scrape(1, 600, 350), 100)
        self.assertEqual(controller.mtp['status'], 'insufficient_data')

    def test_mtp_metrics_invalidate_stale_reset_and_recover_in_static_mode(self):
        controller = Admission(Config(adaptive_admission=False), 0)
        def counters(draft, accepted):
            return {'spec_decode_num_draft_tokens_total': draft,
                    'spec_decode_num_accepted_tokens_total': accepted}
        controller.observe(counters(100, 70), 1)
        controller.observe(counters(200, 150), 2)
        self.assertEqual(controller.mtp['acceptance_ratio'], .8)
        controller.observe({}, 3, resource_pressure=True, metrics_available=False)
        self.assertEqual(controller.mtp['acceptance_ratio'], .8)
        controller.observe({}, 4)
        self.assertEqual(controller.mtp['status'], 'unavailable')
        controller.observe(counters(5, 3), 5)
        self.assertEqual(controller.mtp['status'], 'insufficient_data')
        controller.observe(counters(15, 8), 6)
        self.assertEqual(controller.mtp['acceptance_ratio'], .5)
        controller.observe(counters(2, 1), 7)
        self.assertEqual(controller.mtp['status'], 'counter_reset_or_invalid')
        controller.observe(counters(2, 1), 8)
        self.assertEqual(controller.mtp['status'], 'no_new_drafts')
        self.assertEqual(controller.snapshot(100)['mtp']['status'], 'stale')

    def test_disabled_controller_retains_static_limits(self):
        a = Admission(Config(adaptive_admission=False, max_num_seqs=8), 0)
        for now in range(10):
            a.observe({'kv_cache_usage_perc': .99}, now * 5)
        self.assertEqual(a.limit, 8)

    def test_fast_failures_do_not_shorten_successful_service_retry_estimate(self):
        a = Admission(Config(), 0)
        success = a.enqueue(1, 100, 10, False, 0)
        a.start(success, 0)
        a.finish(success, 10)
        for now, outcome in ((11, 'failed'), (12, 'cancelled')):
            ticket = a.enqueue(1, 100, 10, False, now)
            a.start(ticket, now)
            a.finish(ticket, now+.001, outcome)
        self.assertEqual(a.service_ewma, 10)
        self.assertEqual(a.samples, 1)
        self.assertEqual(a.reserved_tokens, 0)

    def test_cached_choice_invalidates_on_fresh_and_expired_pressure_signals(self):
        a = Admission(Config(max_num_seqs=4), 0)
        a.observe({'kv_cache_usage_perc': .95}, 5)
        ticket = a.enqueue(4, 100, 10, False, 5)
        self.assertFalse(a.can_start(ticket, 5))
        a.observe({'kv_cache_usage_perc': .3}, 6)
        self.assertTrue(a.can_start(ticket, 6))
        self.assertFalse(a.can_start(ticket, 22))
        a.observe({'kv_cache_usage_perc': .3}, 23)
        self.assertTrue(a.can_start(ticket, 23))

    def test_config_rejects_nonfinite_and_wrong_types(self):
        for name, bad in [('adaptive_admission', 1), ('admission_queue_size', True),
                          ('admission_queue_timeout_seconds', float('nan')),
                          ('admission_token_budget', 10**400), ('admission_cooldown_seconds', 0),
                          ('admission_long_concurrency', 0), ('request_timeout_seconds', 10**400),
                          ('max_output_tokens', 10**400), ('max_body_bytes', 10**400),
                          ('tensor_parallel_size', 10**400)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                c = Config()
                setattr(c, name, bad)
                c.validate()

    def test_sse_timing_uses_real_content_and_tracks_failure(self):
        t = StreamTiming()
        self.assertFalse(t.feed(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'))
        self.assertFalse(t.feed(b'data: {"cho'))
        self.assertTrue(t.feed(b'ices":[{"delta":{"content":"ok"}}]}\n\n'))
        self.assertFalse(t.feed(b'data: {"error":{"code":"502"}}\n\n'))
        self.assertTrue(t.error)
        self.assertFalse(t.terminal)
        good = StreamTiming()
        good.feed(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        self.assertTrue(good.terminal)
        multiple = StreamTiming(2)
        multiple.feed(b'data: {"choices":[{"index":0,"finish_reason":"stop"}]}\n\n')
        self.assertFalse(multiple.terminal)
        multiple.feed(b'data: {"choices":[{"index":1,"finish_reason":"stop"}]}\n\n')
        self.assertTrue(multiple.terminal)

    def test_visual_estimate_never_counts_base64_as_text(self):
        body = {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'A' * 10000}}]}]}
        result = estimated_prompt(body, 8192)
        self.assertFalse(result.exact)
        self.assertEqual(result.count, 8192)

    def test_done_gate_preserves_large_content_and_fragmented_terminator(self):
        payload = b'data: {"choices":[{"delta":{"content":"'+b'x'*100000+b'"}}]}\n\n'
        gate = SSEGate()
        chunks = [payload[:500], payload[500:70000], payload[70000:]+b'data: [DO', b'NE]\n\nignored']
        forwarded = b''.join(gate.feed(chunk) for chunk in chunks)
        self.assertEqual(forwarded, payload)
        self.assertTrue(gate.saw_done)
        self.assertEqual(gate.pending, b'')

    def test_gate_and_timing_are_independent_of_chunk_boundaries(self):
        payload = (b'data: {"choices":[{"delta":{"content":"[DONE]"}}]}\r\n\r\n'
                   b'data: {"choices":[{"index":0,"finish_reason":"stop"}]}\n\n')
        wire = payload + b'data:\t[DONE] \r\n\r\nignored'
        for size in range(1, len(wire) + 1):
            gate, timing = SSEGate(), StreamTiming()
            pieces = [gate.feed(wire[i:i+size]) for i in range(0, len(wire), size)]
            self.assertEqual(b''.join(pieces), payload)
            self.assertTrue(gate.saw_done)
            self.assertEqual(sum(timing.feed(piece) for piece in pieces), 1)
            self.assertTrue(timing.terminal)

    def test_mid_line_done_after_cut_through_is_not_a_sentinel(self):
        gate = SSEGate()
        prefix = b'x' * 65537
        self.assertEqual(gate.feed(prefix), prefix)
        self.assertEqual(gate.feed(b'data: [DONE]\ndata: [DONE]\n'), b'data: [DONE]\n')
        self.assertTrue(gate.saw_done)

    def test_large_sse_packet_resynchronizes_for_terminal_without_false_ttft(self):
        timing = StreamTiming()
        self.assertFalse(timing.feed(b'data: {"content":"'+b'x'*(1024*1024+1)))
        self.assertFalse(timing.feed(b'"}\n\ndata: {"choices":[{"index":0,"finish_reason":"stop"}]}\n\n'))
        self.assertTrue(timing.disabled)
        self.assertTrue(timing.terminal)


if __name__ == '__main__':
    unittest.main()
