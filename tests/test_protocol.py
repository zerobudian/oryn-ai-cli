from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from budian.config import Config
from budian.protocol import resolve_protocol
from budian.runtime import preflight
from test_core import fixture


class ProtocolTests(unittest.TestCase):
    def test_invalid_tokenizer_metadata_does_not_raise_attribute_error(self):
        with tempfile.TemporaryDirectory() as d:
            c = Config()
            c.repository.path = d
            (Path(d) / "tokenizer_config.json").write_text('[]')
            with self.assertRaises(ValueError):
                resolve_protocol(c)

    def test_actual_template_selects_parsers_and_overrides_work(self):
        with tempfile.TemporaryDirectory() as d:
            c = Config()
            c.repository.path = d
            (Path(d) / "chat_template.jinja").write_text("<think>reason</think><tool_call><function=name>")
            result = resolve_protocol(c)
            self.assertEqual(result["tool_call_parser"], "qwen3_coder")
            self.assertEqual(result["reasoning_parser"], "qwen3")
            self.assertTrue(result["enable_auto_tool_choice"])
            # Markers, not the model name, selected these parsers.
            self.assertEqual(result["parser_source"], "template_markers")
            self.assertEqual(result["warnings"], [])
            c.tool_call_parser = "custom_parser"
            self.assertEqual(resolve_protocol(c)["tool_call_parser"], "custom_parser")

    def test_no_template_does_not_guess_from_marketing_model_name(self):
        with tempfile.TemporaryDirectory() as d:
            c = Config()
            c.repository.path = d
            self.assertIsNone(resolve_protocol(c)["tool_call_parser"])

    def test_template_file_wins_over_stale_tokenizer_template(self):
        with tempfile.TemporaryDirectory() as d:
            c = Config()
            c.repository.path = d
            (Path(d) / 'chat_template.jinja').write_text('plain custom template')
            (Path(d) / 'tokenizer_config.json').write_text(
                '{"chat_template":"<tool_call><function=old> <think></think>"}')
            result = resolve_protocol(c)
            self.assertIsNone(result['tool_call_parser'])
            self.assertIsNone(result['reasoning_parser'])
            self.assertFalse(result['enable_auto_tool_choice'])

    def test_standard_mode_does_not_require_manual_benchmark_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d))
            c = Config(evidence_path=str(Path(d) / "missing"))
            c.repository.path = d
            gpu = {"index": 0, "name": "synthetic", "uuid": "GPU-fixture", "compute_capability": "8.9", "driver": "fixture", "total_mib": 24000, "free_mib": 23000}
            hardware = {"gpus": [gpu], "packages": {"vllm": "fixture", "torch": "fixture"}, "cuda_runtime": {"available": True}}
            with patch("budian.runtime.detect", return_value=hardware):
                result = preflight(c)
                self.assertTrue(result["ready"])
                self.assertEqual(result["verification_status"], "unverified")
                self.assertTrue(result["warnings"])
                c.verification_mode = "verified"
                self.assertFalse(preflight(c)["ready"])
