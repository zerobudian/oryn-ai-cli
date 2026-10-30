import unittest
import httpx

from budian.evaluation import evaluate_case, score_text


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_deep_upstream_json_is_a_failed_case(self):
        case = {"id": "fixture", "messages": [], "expectation": {"exact": "x"}}
        raw = '[' * 2000 + '0' + ']' * 2000
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=raw))) as client:
            row = await evaluate_case(client, 'http://test', 'key', 'test', case, 2)
        self.assertFalse(row['ok'])

    async def test_error_payload_and_malformed_choices_are_failed_cases(self):
        case = {"id": "fixture", "messages": [{"role": "user", "content": "test"}],
                "expectation": {"exact": "x"}}
        valid = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        for body in ({**valid, "error": {"message": "failed"}}, {"choices": [None]},
                     {"choices": [{"message": []}]}, [], {"choices": []}):
            with self.subTest(body=body):
                async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body))) as client:
                    row = await evaluate_case(client, "http://test", "key", "test", case, 2)
                    self.assertFalse(row["ok"])

    async def test_server_usage_extensions_and_finish_reason_do_not_leak_text(self):
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "123"}, "finish_reason": "private server text"}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 4,
                          "prompt": "private input", "details": {"output": "private output"}}})
        case = {"id": "fixture", "messages": [{"role": "user", "content": "private input"}],
                "expectation": {"exact": "123"}}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            row = await evaluate_case(client, "http://test", "test-key", "budian", case, 16)
        self.assertTrue(row["ok"])
        self.assertEqual(row["usage"], {"prompt_tokens": 32, "completion_tokens": 4})
        self.assertIsNone(row["finish_reason"])
        self.assertNotIn("private", str(row))

    def test_explicit_scoring(self):
        self.assertEqual(score_text("答案 123", {"contains_all": ["123"], "contains_none": ["456"]}), 1)
        self.assertEqual(score_text(" 123\n", {"exact": "123"}), 1)
        with self.assertRaises(ValueError):
            score_text("", {"contains_all": []})

    async def test_report_does_not_store_text_and_checks_actual_token_count(self):
        def handler(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": "private output 123"}, "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 32, "completion_tokens": 4}})
        case = {"id": "fixture", "messages": [{"role": "user", "content": "private input"}],
                "expectation": {"contains_all": ["123"]}, "input_tokens": 32}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            row = await evaluate_case(client, "http://test", "test-key", "budian", case, 16)
            self.assertTrue(row["ok"])
            self.assertEqual(row["score"], 1)
            self.assertNotIn("private", str(row))
            case["input_tokens"] = 31
            row = await evaluate_case(client, "http://test", "test-key", "budian", case, 16)
            self.assertFalse(row["ok"])
