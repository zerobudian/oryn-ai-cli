import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from budian.config import NATIVE_CONTEXT_CEILING, Config, load
from budian.hardware import recommend
from budian.model import inspect_model, role
from budian.model_profile import TARGET_MODEL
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


def qwen4_report():
    """Inspection-style report for the declared Qwen4-35B-A3B checkpoint facts."""
    p = TARGET_MODEL
    linear = p.linear_attention
    text = {
        "model_type": p.text_model_type,
        "hidden_size": p.hidden_size, "num_hidden_layers": p.num_hidden_layers,
        "num_attention_heads": p.num_attention_heads,
        "num_key_value_heads": p.num_key_value_heads, "head_dim": p.head_dim,
        "layer_types": list(p.layer_types),
        "max_position_embeddings": p.max_position_embeddings, "vocab_size": p.vocab_size,
        "num_experts": p.num_experts, "num_experts_per_tok": p.experts_per_token,
        "moe_intermediate_size": p.moe_intermediate_size,
        "shared_expert_intermediate_size": p.shared_expert_intermediate_size,
        "mtp_num_hidden_layers": p.mtp_layers,
        "mtp": {"hybrid": True, "num_hidden_layers": 1},
        "linear_num_key_heads": linear["linear_num_key_heads"],
        "linear_key_head_dim": linear["linear_key_head_dim"],
        "linear_num_value_heads": linear["linear_num_value_heads"],
        "linear_value_head_dim": linear["linear_value_head_dim"],
        "linear_conv_kernel_dim": linear["linear_conv_kernel_dim"],
        "mamba_ssm_dtype": linear["mamba_ssm_dtype"],
        # PLE / Engram host-resident lookup table declared by the checkpoint.
        "ple_layer_ids": list(p.ple_layers),
        "ple_embed_dim": 2048,
        "ngram_vocab_size_base": 10_000_000,
    }
    return {"model_type": p.model_type, "architectures": list(p.architectures),
            "text_config": text,
            "vision_config": {"depth": p.vision_layers, "hidden_size": p.vision_hidden_size},
            "mtp_config": text["mtp"], "weight_bytes": 113_646_722_552}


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
        for k, value in [("max_model_len", NATIVE_CONTEXT_CEILING + 1), ("cache_ttl_seconds", 3601), ("kv_cache_dtype", "mxfp8")]:
            with self.assertRaises(ValueError):
                Config(**{k: value}).validate()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            Config().save(p)
            self.assertEqual(load(p).repository.path, "")
            # load() resolves symlinks (macOS /var -> /private/var), so compare
            # against the resolved fixture directory rather than its spelling.
            self.assertTrue(load(p).repository.download_dir.startswith(str(Path(d).resolve())))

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


class Qwen4ConsumerTests(unittest.TestCase):
    def test_inspect_model_reports_vision_and_mtp_configs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            config = {"model_type": "qwen4_moe",
                      "architectures": ["Qwen4MoeForConditionalGeneration"],
                      "text_config": {"model_type": "qwen4_moe_text",
                                      "mtp": {"hybrid": True, "num_hidden_layers": 1}},
                      "vision_config": {"depth": 27, "hidden_size": 1152}}
            (root / "config.json").write_text(json.dumps(config))
            report = inspect_model(root)
            self.assertEqual(report["vision_config"], {"depth": 27, "hidden_size": 1152})
            self.assertEqual(report["mtp_config"], {"hybrid": True, "num_hidden_layers": 1})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fixture(root)
            report = inspect_model(root)
            self.assertIsNone(report["vision_config"])
            self.assertIsNone(report["mtp_config"])

    def test_role_candidates_classify_qwen4_families_keep_old_rules(self):
        cases = [
            ("model.layers.0.linear_attn.conv1d.weight", "attention", "MXFP8_or_BF16"),
            ("model.layers.3.linear_attention.in_proj_qkv.weight", "attention", "MXFP8_or_BF16"),
            ("model.layers.3.indexer.k_cache.weight", "attention", "MXFP8_or_BF16"),
            ("model.visual.blocks.0.attn.qkv.weight", "vision_encoder", "BF16_or_FP8"),
            ("model.vision_tower.encoder.weight", "vision_encoder", "BF16_or_FP8"),
            ("model.layers.2.ple_embedding.weight", "embedding_or_head", "undecided"),
            ("model.ngram_embed.weight", "embedding_or_head", "undecided"),
            ("model.layers.0.self_attn.q_proj.weight", "attention", "MXFP8_or_BF16"),
            ("model.layers.0.mlp.gate.router.weight", "sensitive", "BF16"),
            ("model.layers.0.input_layernorm.weight", "sensitive", "BF16"),
            ("mtp.fc.weight", "mtp", "independent_validation"),
            ("model.layers.0.mlp.experts.0.w1.weight", "routed_expert_candidate", "MXFP4_candidate"),
            ("model.layers.0.mlp.shared_expert.w2.weight", "non_routed_ffn_candidate", "MXFP8_or_BF16"),
            ("model.embed_tokens.weight", "embedding_or_head", "undecided"),
            ("totally.unknown.weight", "unclassified", "manual_review"),
        ]
        for name, group, target in cases:
            with self.subTest(name=name):
                self.assertEqual(role(name), (group, target))

    def test_recommend_uses_declared_profile_geometry_and_recipe_baseline(self):
        result = recommend(qwen4_report(), {"gpus": []}, Config(kv_cache_dtype="bfloat16"))
        summary = result["model_profile"]
        self.assertEqual(summary["name"], "Qwen4-35B-A3B")
        self.assertEqual(summary["repo_id"], "Qwen/Qwen4-35B-A3B")
        self.assertTrue(summary["hybrid"])
        self.assertEqual(summary["full_attention_layers"], 10)
        self.assertEqual(summary["linear_attention_layers"], 30)
        self.assertEqual(summary["native_context"], 1048576)
        self.assertTrue(summary["moe"])
        self.assertEqual(summary["mtp_layers"], 1)
        self.assertTrue(summary["vision"])
        self.assertEqual(summary["declaration"], "checkpoint_config")
        self.assertEqual(result["kv_bytes_per_token_per_sequence"], 20480)
        geometry = result["kv_geometry"]
        self.assertEqual(geometry["full_attention_layers"], 10)
        self.assertEqual(geometry["kv_cache_dtype"], "bfloat16")
        self.assertEqual(geometry["dtype_source"], "server_config")
        self.assertEqual(result["weights_baseline_bytes"], 39_700_000_000)
        self.assertEqual(result["weights_baseline_source"], "recipe_fp8_default")
        self.assertEqual(result["weight_bytes_on_disk"], 113_646_722_552)
        host_requirement = result["host_memory_requirement"]
        # 20.48B declared elements at the declared storage dtype (undeclared ->
        # BF16) is 40.96 GB, not the recipe's FP8 example number.
        self.assertEqual(host_requirement["host_ngram_bytes"], 40_960_000_000)
        self.assertEqual(host_requirement["elements"], 20_480_000_000)
        self.assertEqual(host_requirement["embedding_dtype"], "bfloat16")
        self.assertEqual(host_requirement["element_bytes"], 2.0)
        self.assertEqual(host_requirement["table_source"], "declared ple_embedding_dtype")
        self.assertEqual(host_requirement["linear_state_bytes_per_sequence"], 66_060_288)
        # The recurrent state shares the KV cache pool: it is deducted once per
        # concurrency slot (hw-matrix §1.3; GDN bf16 conv + fp32 ssm + PLE +
        # MTP=3 conv columns).
        budget = result["kv_budget"]
        self.assertEqual(budget["linear_state_bytes_per_sequence"], 66_060_288)
        self.assertEqual(budget["linear_state_total_bytes"], 66_060_288 * 4)  # default max_num_seqs
        self.assertEqual(geometry["linear_state_bytes_per_sequence"], 66_060_288)
        self.assertEqual(result["linear_state"]["mtp_speculative_tokens"], 3)
        self.assertEqual(result["linear_state"]["ple_short_conv_bytes"], 147_456)
        self.assertIn("linear_state_occupies_kv_cache_pool", result["warnings"])
        self.assertIn("checkpoint_weights_exceed_recipe_fp8_baseline", result["warnings"])
        self.assertNotIn("kv_geometry_unavailable", result["warnings"])
        json.dumps(result)
        # 1M native context at BF16: 20,480 B/token -> 20.0 GiB of KV.
        self.assertAlmostEqual(result["kv_bytes_per_token_per_sequence"] *
                               summary["native_context"] / 2**30, 20.0, places=1)

    def test_linear_state_accounting_matches_the_hardware_matrix(self):
        from budian.hardware import linear_state_accounting
        from budian.model_profile import TARGET_MODEL
        state = linear_state_accounting(TARGET_MODEL, Config())
        self.assertEqual(state["gdn_bytes"], 64_389_120)   # 30 layers conv bf16 + ssm fp32
        self.assertEqual(state["ple_short_conv_bytes"], 147_456)
        self.assertEqual(state["mtp_speculative_tokens"], 3)  # recipe MTP default
        self.assertEqual(state["mtp_state_bytes"], 1_523_712)
        self.assertEqual(state["bytes_per_sequence"], 66_060_288)  # 63.0 MiB
        self.assertEqual(state["conv_element_bytes"], 2)
        self.assertEqual(state["ssm_element_bytes"], 4)
        self.assertIn("shares the KV cache pool", state["scope"])
        no_mtp = linear_state_accounting(TARGET_MODEL, Config(mtp_enabled=False))
        self.assertEqual(no_mtp["bytes_per_sequence"], 64_536_576)  # 61.5 MiB
        one_step = linear_state_accounting(TARGET_MODEL, Config(mtp_draft_tokens=1))
        self.assertEqual(one_step["bytes_per_sequence"], 65_044_480)

    def test_recommend_deducts_linear_state_from_the_kv_budget(self):
        # A 32 GB card whose checkpoint weights would otherwise fit: the GDN
        # recurrent state is allocated from the same pool, so the context
        # estimate must shrink by the state bytes of every concurrency slot.
        import copy
        report = qwen4_report()
        report["weight_bytes"] = 10_000_000_000
        report["model_type"] = "declared_hybrid_fixture"  # no recipe engine attached
        config = Config(kv_cache_dtype="bfloat16", max_model_len=1_048_576, max_num_seqs=4)
        card = {"name": "32GB fixture", "total_mib": 32768, "free_mib": 32768,
                "compute_capability": "12.0"}
        hardware = {"gpus": [card]}
        with_state = recommend(report, hardware, config)
        without = copy.deepcopy(report)
        for key in ("linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
                    "linear_value_head_dim", "linear_conv_kernel_dim", "mamba_ssm_dtype"):
            without["text_config"].pop(key)
        without_state = recommend(without, hardware, config)
        self.assertIsNone(without_state["linear_state"])
        self.assertIsNotNone(with_state["linear_state"])
        state_bytes = with_state["linear_state"]["bytes_per_sequence"]
        state_total = state_bytes * config.max_num_seqs
        self.assertEqual(state_total, with_state["kv_budget"]["linear_state_total_bytes"])
        budget = min(card["free_mib"] * 2**20, card["total_mib"] * 2**20 * 0.85) * 0.8
        kv_scale = with_state["kv_bytes_per_token_per_sequence"] * config.max_num_seqs
        expected_without = min(config.max_model_len, int((budget - 10_000_000_000) / kv_scale))
        expected_with = min(config.max_model_len, int((budget - 10_000_000_000 - state_total) / kv_scale))
        self.assertEqual(without_state["gpu_recommendations"][0]
                         ["estimated_context_at_requested_concurrency"], expected_without)
        self.assertEqual(with_state["gpu_recommendations"][0]
                         ["estimated_context_at_requested_concurrency"], expected_with)
        self.assertLess(expected_with, expected_without)
        row = with_state["gpu_recommendations"][0]
        self.assertEqual(row["linear_state_bytes_total"], state_total)
        self.assertEqual(row["kv_budget_bytes_after_weights_and_state"],
                         budget - 10_000_000_000 - state_total)

    def test_recommend_nvfp4_kv_gate_matches_qsa_and_default_policy(self):
        report = qwen4_report()
        ada = {"gpus": [{"name": "L40S", "total_mib": 46000, "free_mib": 46000,
                         "compute_capability": "8.9"}]}
        result = recommend(report, ada, Config())
        # Ada supports NVFP4 storage but the INT4 preset cannot use that layout.
        self.assertEqual(result["kv_geometry"]["requested_kv_cache_dtype"], "int4")
        self.assertIsNone(result["kv_bytes_per_token_per_sequence"])
        self.assertIsNone(result["gpu_recommendations"][0]["estimated_context_at_requested_concurrency"])
        self.assertIn("nvfp4_kv_engine_supported_not_oryn_default_outside_sm100",
                      result["warnings"])
        self.assertTrue(result["nvfp4_kv_policy"]["engine_supported"])
        self.assertFalse(result["nvfp4_kv_policy"]["oryn_default_selected"])
        self.assertTrue(result["nvfp4_kv_policy"]["qat_required"])
        self.assertEqual(result["kv_geometry"]["nvfp4_kv_policy"]["head_dim"], 256)
        sm120 = {"gpus": [{"name": "RTX 5090", "total_mib": 32000, "free_mib": 32000,
                           "compute_capability": "12.0"}]}
        result = recommend(report, sm120, Config())
        self.assertTrue(result["nvfp4_kv_policy"]["engine_supported"])
        self.assertTrue(result["nvfp4_kv_policy"]["oryn_default_selected"])
        sm100 = {"gpus": [{"name": "B200", "total_mib": 180000, "free_mib": 180000,
                           "compute_capability": "10.0"}]}
        result = recommend(report, sm100, Config())
        self.assertNotIn("qsa_nvfp4_kv_unsupported_on_sm120", result["warnings"])
        self.assertNotIn("nvfp4_kv_engine_supported_not_oryn_default_outside_sm100",
                         result["warnings"])
        self.assertTrue(result["nvfp4_kv_policy"]["engine_supported"])
        self.assertTrue(result["nvfp4_kv_policy"]["oryn_default_selected"])
        head_dim = {"gpus": [{"name": "B200", "total_mib": 180000, "free_mib": 180000,
                              "compute_capability": "10.0"}]}
        profile = report["text_config"]
        profile["head_dim"] = 128
        result = recommend(report, head_dim, Config())
        self.assertFalse(result["nvfp4_kv_policy"]["engine_supported"])
        self.assertIn("qsa_nvfp4_kv_unsupported_on_detected_hardware", result["warnings"])

    def test_recommend_auto_kv_dtype_uses_recipe_nvfp4_ratio(self):
        result = recommend(qwen4_report(), {"gpus": []}, Config())
        self.assertEqual(result["kv_bytes_per_token_per_sequence"], 5689)  # round(20480 / 3.6)
        geometry = result["kv_geometry"]
        self.assertEqual(geometry["kv_cache_dtype"], "nvfp4")
        self.assertEqual(geometry["dtype_source"], "engine_recipe_default")
        self.assertEqual(geometry["compression_from_bf16"], 3.6)
        self.assertAlmostEqual(geometry["element_bytes"], 2 / 3.6, places=9)
        self.assertIn("recipes.vllm.ai", geometry["dtype_recipe"])
        fp8 = recommend(qwen4_report(), {"gpus": []}, Config(kv_cache_dtype="fp8"))
        self.assertEqual(fp8["kv_bytes_per_token_per_sequence"], 10240)
        self.assertEqual(fp8["kv_geometry"]["kv_cache_dtype"], "fp8")

    def test_recommend_warns_when_recipe_weights_exceed_gpu_budget(self):
        report = qwen4_report()
        small = {"gpus": [{"name": "RTX 5090 48GB", "total_mib": 48000, "free_mib": 48000,
                           "compute_capability": "12.0"}]}
        result = recommend(report, small, Config(kv_cache_dtype="bfloat16"))
        self.assertIn("gpu_weights_exceed_budget", result["warnings"])
        row = result["gpu_recommendations"][0]
        self.assertEqual(row["weights_baseline_bytes"], 39_700_000_000)
        self.assertEqual(row["weights_baseline_source"], "recipe_fp8_default")
        self.assertFalse(row["weights_baseline_fits"])
        self.assertEqual(row["estimated_context_at_requested_concurrency"], 0)
        big = {"gpus": [{"name": "H200 141GB", "total_mib": 143000, "free_mib": 143000,
                         "compute_capability": "9.0"}]}
        result = recommend(report, big, Config(kv_cache_dtype="bfloat16"))
        self.assertNotIn("gpu_weights_exceed_budget", result["warnings"])
        self.assertTrue(result["gpu_recommendations"][0]["weights_baseline_fits"])
        self.assertGreater(result["gpu_recommendations"][0]["estimated_context_at_requested_concurrency"], 0)

    def test_recommend_profile_without_full_attention_has_no_kv_estimate(self):
        report = qwen4_report()
        report["text_config"]["layer_types"] = ["linear_attention"] * 40
        result = recommend(report, {"gpus": []}, Config())
        self.assertIsNone(result["kv_bytes_per_token_per_sequence"])
        self.assertIsNone(result["kv_geometry"])
        self.assertIn("kv_geometry_unavailable", result["warnings"])

    def test_recommend_without_profile_keeps_legacy_estimate(self):
        report = {"text_config": {"hidden_size": 64, "num_hidden_layers": 2,
                                  "num_attention_heads": 4, "num_key_value_heads": 2,
                                  "head_dim": 16}, "weight_bytes": 10}
        result = recommend(report, {"gpus": []}, Config())
        self.assertEqual(result["kv_bytes_per_token_per_sequence"], 2 * 2 * 2 * 16 * 2)
        self.assertNotIn("model_profile", result)
        self.assertNotIn("kv_geometry", result)
        self.assertTrue(result["assumptions"].startswith("single GPU; full-attention"))

    def test_engram_config_validation_is_strict_and_optional(self):
        Config(engram_config=None).validate()
        Config(engram_config={}).validate()
        Config(engram_config={"cpu_offload": True, "disk_offload": False,
                              "embedding_across_dp": True, "dp_shared_memory": None,
                              "use_thp": False}).validate()
        for kwargs in ({"engram_config": {"cpu_offload": 1}},
                       {"engram_config": {"unknown": True}},
                       {"engram_config": {"use_thp": "yes"}},
                       {"engram_config": {"dp_shared_memory": "x"}},
                       {"engram_config": {"dp_shared_memory": True, "cpu_offload": False}},
                       {"engram_config": {"use_thp": True, "dp_shared_memory": True}},
                       {"engram_config": []},
                       {"engram_config": "cpu_offload=true"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(json.dumps({"retention": "zdr"}))
            self.assertIsNone(load(path).engram_config)

    def test_recommend_warns_only_when_host_ram_cannot_hold_the_table(self):
        report = qwen4_report()
        roomy = recommend(report, {"gpus": [], "host_memory": {"total_bytes": 86 << 30,
                                                              "available_bytes": 70 << 30}}, Config())
        requirement = roomy["host_memory_requirement"]
        self.assertEqual(requirement["host_ngram_bytes"], 40_960_000_000)
        self.assertEqual(requirement["elements"], 20_480_000_000)
        self.assertEqual(requirement["embedding_dtype"], "bfloat16")
        self.assertNotIn("host_ram_below_ngram_table_requirement", roomy["warnings"])
        short = recommend(report, {"gpus": [], "host_memory": {"total_bytes": 86 << 30,
                                                              "available_bytes": 8 << 30}}, Config())
        self.assertIn("host_ram_below_ngram_table_requirement", short["warnings"])


REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTIVE_TOOL = REPO_ROOT / "tools/validate_adaptive_cpu.py"

NEW_STYLE_ADAPTIVE_VERIFICATION = """
@triton.jit(do_not_specialize=["num_reqs", "draft_budget"])
def _assign_draft_token_budget_kernel(confidence_probs_ptr, idx_mapping_ptr, capacities_ptr,
                                      survival_ptr, num_reqs, draft_budget, NUM_STEPS):
    pass


def assign_draft_token_budget(confidence_probs, idx_mapping, capacities, draft_budget, survival):
    num_steps = confidence_probs.shape[1]
    _assign_draft_token_budget_kernel[(1,)](confidence_probs, idx_mapping, capacities,
                                            survival, idx_mapping.shape[0], draft_budget,
                                            NUM_STEPS=num_steps)


def build_cost_tables_from_curves(draft_curve, verify_curve, max_num_reqs, max_batch_tokens,
                                  cudagraph_limit=0):
    raise RuntimeError("synthetic snapshot: cost tables are not evaluated in this test")


class AdaptiveVerificationManager:
    def get_num_tokens(self, num_tokens_per_req, draft_tokens):
        raise RuntimeError("synthetic snapshot: selection is not evaluated in this test")
"""


class AdaptiveCpuToolTests(unittest.TestCase):
    def run_tool(self, upstream, output):
        return subprocess.run([sys.executable, str(ADAPTIVE_TOOL),
                               "--upstream", str(upstream), "--output", str(output)],
                              capture_output=True, text=True)

    def test_help_and_missing_snapshot_do_not_crash(self):
        help_result = subprocess.run([sys.executable, str(ADAPTIVE_TOOL), "--help"],
                                     capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("usage", help_result.stdout.lower())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "report.json"
            result = self.run_tool(root / "missing", output)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.returncode, 3)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "pending_verification")
            self.assertEqual(report["pending_verification"][0]["reason"],
                             "adaptive_verification_module_missing")

    def test_renamed_triton_allocator_is_reported_as_pending_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            module = root / "vllm/v1/worker/gpu/spec_decode/adaptive_verification.py"
            module.parent.mkdir(parents=True)
            module.write_text(NEW_STYLE_ADAPTIVE_VERIFICATION)
            output = root / "report.json"
            result = self.run_tool(root, output)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.returncode, 3)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "pending_verification")
            allocation = next(item for item in report["pending_verification"]
                              if item["check"] == "confidence and zero-budget allocation")
            self.assertEqual(allocation["reason"], "triton_launcher_requires_gpu")
            diagnostics = allocation["diagnostics"]
            self.assertTrue(diagnostics["kernel_present"])
            self.assertTrue(diagnostics["kernel_decorated_with_triton_jit"])
            self.assertTrue(diagnostics["num_steps_from_confidence_shape"])
            self.assertTrue(diagnostics["survival_scratch_argument"])

    def test_real_new_snapshot_runs_cpu_checks_and_keeps_allocation_pending(self):
        archive = REPO_ROOT / "upstream/archives/vllm-upstream.tar.gz"
        if not archive.is_file():
            self.skipTest("upstream archive is not available")
        import tarfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "vllm/v1/worker/gpu/spec_decode/adaptive_verification.py"
            target.parent.mkdir(parents=True)
            found = False
            with tarfile.open(archive) as tar:
                for member in tar:
                    if member.name.endswith("vllm/v1/worker/gpu/spec_decode/adaptive_verification.py"):
                        target.write_bytes(tar.extractfile(member).read())
                        found = True
                        break
            if not found:
                self.skipTest("adaptive_verification.py is not in the archive")
            output = root / "report.json"
            result = self.run_tool(root, output)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.returncode, 3)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "pending_verification")
            self.assertIn("graph-padded cost table", report["checks"])
            self.assertIn("measured-cost budget selection", report["checks"])
            allocation = next(item for item in report["pending_verification"]
                              if item["check"] == "confidence and zero-budget allocation")
            self.assertEqual(allocation["reason"], "triton_launcher_requires_gpu")


def _synthetic_gpu(index, capability, mib=24576):
    return {"index": index, "compute_capability": capability, "total_mib": mib,
            "free_mib": mib, "uuid": f"GPU-test-{index}", "name": "synthetic GPU",
            "driver": "synthetic"}


class Qwen4Nvfp4GateTests(unittest.TestCase):
    """The NVFP4 KV gate is one shared QSA-aligned implementation."""

    def test_nvfp4_gate_matches_qsa_head_dim_and_major_checks(self):
        from budian.optimization import nvfp4_kv_capable, nvfp4_kv_supported
        for capability in ("8.9", "9.0", "10.0", "10.1", "10.3", "11.0", "12.0", "12.1"):
            with self.subTest(capability=capability):
                self.assertTrue(nvfp4_kv_supported([capability], 256))
        for capability in ("7.5", "8.0", "13.0"):
            with self.subTest(capability=capability):
                self.assertFalse(nvfp4_kv_supported([capability], 256))
        # head_dim is part of the QSA condition, not a documentation detail.
        self.assertFalse(nvfp4_kv_supported(["10.0"], 128))
        self.assertFalse(nvfp4_kv_supported(["10.0"], None))
        self.assertFalse(nvfp4_kv_supported([], 256))
        self.assertFalse(nvfp4_kv_supported([None], 256))
        self.assertTrue(nvfp4_kv_supported(["10.0", "10.3"], 256))
        self.assertTrue(nvfp4_kv_supported(["10.0", "12.0"], 256))
        self.assertTrue(nvfp4_kv_capable(["9.0"]))


class Qwen4MoeBackendGateTests(unittest.TestCase):
    def config(self, **fields):
        config = Config(**fields)
        config.repository.repo_id = "Qwen/Qwen4-35B-A3B"
        return config

    def test_explicit_moe_backend_with_unsupported_hardware_blocks_the_launch(self):
        from budian.optimization import moe_backend_support, resolve
        self.assertTrue(moe_backend_support("deep_gemm_mega_moe", ["9.0"]))
        self.assertTrue(moe_backend_support("deep_gemm_mega_moe", ["10.0"]))
        self.assertFalse(moe_backend_support("deep_gemm_mega_moe", ["8.9"]))
        self.assertFalse(moe_backend_support("deep_gemm_mega_moe", ["12.0"]))
        self.assertFalse(moe_backend_support("b12x", ["10.0"]))
        self.assertTrue(moe_backend_support("b12x", ["12.0"]))
        self.assertIsNone(moe_backend_support("triton", ["8.9"]))
        self.assertIsNone(moe_backend_support("deep_gemm_mega_moe", []))
        for capability in ("8.9", "12.0"):
            with self.subTest(capability=capability):
                plan = resolve(self.config(moe_backend="deep_gemm_mega_moe"),
                               {"gpus": [_synthetic_gpu(0, capability, 48000)]})
                self.assertTrue(any("moe backend deep_gemm_mega_moe is unsupported"
                                    in problem for problem in plan["problems"]))
                self.assertTrue(plan["moe_backend"]["hardware_unsupported"])
                self.assertEqual(plan["moe_backend"]["required_capability_majors"], [9, 10])
                # The explicit choice is preserved; it is not rewritten to auto.
                self.assertEqual(plan["options"]["moe_backend"], "deep_gemm_mega_moe")
        supported = resolve(self.config(moe_backend="deep_gemm_mega_moe"),
                            {"gpus": [_synthetic_gpu(0, "10.0", 180000)]})
        self.assertFalse(any("moe backend" in problem for problem in supported["problems"]))
        self.assertFalse(supported["moe_backend"].get("hardware_unsupported", False))

    def test_explicit_sm12x_fp4_backend_is_blocked_on_other_architectures(self):
        from budian.optimization import resolve
        plan = resolve(self.config(moe_backend="b12x"),
                       {"gpus": [_synthetic_gpu(0, "10.0", 180000)]})
        self.assertTrue(any("moe backend b12x is unsupported" in problem
                            for problem in plan["problems"]))
        sm120 = resolve(self.config(moe_backend="b12x"),
                        {"gpus": [_synthetic_gpu(0, "12.0", 48000)]})
        self.assertFalse(any("moe backend" in problem for problem in sm120["problems"]))


if __name__ == "__main__":
    unittest.main()
