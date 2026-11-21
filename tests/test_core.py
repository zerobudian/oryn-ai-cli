import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from budian.config import Config, load
from budian.hardware import recommend
from budian.model import inspect_model
from budian.repository import repo_id
from budian.runtime import command, preflight


def fixture(root):
    config = {"model_type": "custom_fixture", "architectures": ["SyntheticFixture"],
              "max_position_embeddings": 131072, "num_hidden_layers": 2,
              "num_key_value_heads": 2, "num_attention_heads": 4, "hidden_size": 16}
    (root / "config.json").write_text(json.dumps(config))
    name = "model.layers.0.self_attn.q_proj.weight"
    header = json.dumps({name: {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b'\0' * 8)
    return name


class CoreTests(unittest.TestCase):
    def test_removed_openjev_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'OpenJEV has been removed'):
            Config(safety_backend='openjev_06').validate()
        self.assertEqual(Config().validate().safety_backend, 'disabled')

    def test_system_prompt_configuration_is_explicit_bounded_and_valid_unicode(self):
        Config().validate()
        Config(system_prompt='future prompt').validate()
        Config(system_prompt_enabled=True, system_prompt='configured').validate()
        for kwargs in ({'system_prompt_enabled': True, 'system_prompt': ''}, {'system_prompt_enabled': 'true'},
                       {'system_prompt': 123}, {'system_prompt': '\ud800'},
                       {'system_prompt': 'x' * 32769}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()
    def test_default_api_port_and_explicit_legacy_port(self):
        self.assertEqual(Config().validate().port, 6006)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'config.json'
            path.write_text(json.dumps({'port': 8000}))
            self.assertEqual(load(path).port, 8000)

    def test_invalid_model_metadata_has_clear_validation_errors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            for data in ({"quantization_config": []}, {"text_config": {"quantization_config": "fp8"}},
                         {"num_hidden_layers": True}, {"max_position_embeddings": -1}):
                (root / "config.json").write_text(json.dumps(data))
                with self.subTest(data=data), self.assertRaises(ValueError):
                    inspect_model(root)

    def test_invalid_safetensors_dtype_and_duplicate_keys_are_rejected(self):
        from budian.model import headers
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.safetensors"
            descriptor = '{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}'
            for raw in ('{"a":' + descriptor + ',"a":' + descriptor + '}',
                        '{"a":' + descriptor.replace('BF16', 'UNKNOWN') + '}'):
                data = raw.encode()
                p.write_bytes(struct.pack('<Q', len(data)) + data + b'\0\0')
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    headers(p)

    def test_fractional_head_geometry_does_not_produce_a_misleading_kv_estimate(self):
        c = Config()
        report = {"text_config": {"num_hidden_layers": 2, "num_key_value_heads": 2,
                                  "hidden_size": 16, "num_attention_heads": 3}, "weight_bytes": 10}
        self.assertIsNone(recommend(report, {"gpus": []}, c)["kv_bytes_per_token_per_sequence"])

    def test_empty_adapter_metadata_is_still_an_unmerged_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            (root / "adapter_config.json").write_text('{}')
            c = Config()
            c.repository.path = d
            h = {"gpus": [], "packages": {"vllm": None, "torch": None}}
            with patch("budian.runtime.detect", return_value=h):
                report = preflight(c)
            self.assertTrue(any("unmerged LoRA checkpoint" in p for p in report["problems"]))

    def test_metadata_parser_rejects_nonfinite_and_deep_json(self):
        from budian.model import json_object
        for raw in ('{"scale":1e999}', '{"scale":NaN}', '[' * 2000 + '0' + ']' * 2000):
            with self.subTest(raw=raw[:40]), self.assertRaises(ValueError):
                json_object(raw)


    def test_model_inventory_fingerprint_detects_weight_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            name = fixture(root)
            a = inspect_model(d, True)
            self.assertEqual(a["tensors"][name]["role_candidate"], "attention")
            with (root / "model.safetensors").open("r+b") as f:
                f.seek(-1, 2)
                f.write(b'1')
            self.assertNotEqual(a["fingerprint"], inspect_model(d, True)["fingerprint"])

    def test_corrupt_shards_fail(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            p = root / "model.safetensors"
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                inspect_model(d)

    def test_unknown_structure_never_gets_kv_estimate(self):
        c = Config()
        result = recommend({"text_config": {"layer_types": ["linear_attention"]}, "weight_bytes": 10}, {"gpus": []}, c)
        self.assertIsNone(result["kv_bytes_per_token_per_sequence"])

    def test_config_bounds_and_paths(self):
        for k, value in [("max_model_len", 264 * 1024 + 1), ("cache_ttl_seconds", 3601), ("kv_cache_dtype", "mxfp8")]:
            with self.assertRaises(ValueError):
                Config(**{k: value}).validate()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            Config().save(p)
            self.assertEqual(load(p).repository.path, "")
            self.assertTrue(load(p).repository.download_dir.startswith(d))

    def test_invalid_backend_and_path_types_are_rejected_at_validation(self):
        for name, value in (("moe_backend", None), ("safety_model_path", []), ("safety_base_path", 1),
                            ("api_key_env", "BAD=NAME"), ("performance_profile", [])):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Config(**{name: value}).validate()

    def test_huge_config_integers_are_validation_errors(self):
        for name in ("gpu_memory_utilization", "temperature", "top_p", "safety_timeout_seconds",
                     "cache_reset_timeout_seconds", "cache_pressure_threshold", "safety_deny_threshold",
                     "cpu_kv_cache_gib", "host_ram_reserve_gib"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Config(**{name: 10**400}).validate()
        config = Config()
        config.repository.min_free_gib = 10**400
        with self.assertRaises(ValueError):
            config.validate()

    def test_repo_urls_are_not_arbitrary_downloads(self):
        self.assertEqual(repo_id("https://huggingface.co/org/model", "huggingface"), "org/model")
        for value in ("待配置", "https://evil.example/org/model", "../model", "org/model/tree/main"):
            with self.assertRaises(ValueError):
                repo_id(value, "huggingface")

    def test_preflight_requires_real_evidence_and_full_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            c = Config(evidence_path=str(root / 'missing.json'), verification_mode="verified")
            c.repository.path = d
            h = {"gpus": [], "packages": {"vllm": None, "torch": None}}
            with patch("budian.runtime.detect", return_value=h):
                result = preflight(c)
            self.assertFalse(result["ready"])
            self.assertIn("precision_map must cover every actual tensor exactly", result["problems"])
            cmd = command(c, {})
            self.assertNotIn("--quantization", cmd)
            self.assertIn("--enable-prefix-caching", cmd)

    def test_requested_awq_experiment_requires_separate_gpu_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            c = Config(evidence_path=str(root / 'missing.json'), verification_mode='verified')
            c.repository.path = directory
            hardware = {'gpus': [], 'packages': {'vllm': None, 'torch': None}}
            with patch('budian.runtime.detect', return_value=hardware), \
                 patch.dict('os.environ', {'ORYN_AWQ_CHUNKED_REPACK': '1'}):
                result = preflight(c)
            self.assertTrue(result['expected_environment']['awq_chunked_repack']['requested'])
            self.assertIn('verification missing: awq_chunked_installed_source', result['problems'])
            self.assertIn('verification missing: awq_chunked_cuda_bitwise', result['problems'])
            self.assertIn('verification missing: awq_chunked_loading_stability', result['problems'])


if __name__ == "__main__":
    unittest.main()
