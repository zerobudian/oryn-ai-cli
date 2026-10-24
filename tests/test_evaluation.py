import unittest
import httpx

from budian.evaluation import evaluate_case, score_text


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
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
