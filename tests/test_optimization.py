import unittest
import tempfile
import json
from pathlib import Path
from budian.config import Config
from budian.optimization import resolve, selected_devices, tuning_grid
from budian.runtime import command


def gpu(index, cap, mib=24576, name="synthetic GPU"):
    return {"index": index, "compute_capability": cap, "total_mib": mib, "free_mib": mib,
            "uuid": f"GPU-test-{index}", "name": name, "driver": "synthetic"}


class OptimizationTests(unittest.TestCase):
    def test_ada_int4_enables_architecture_policy_without_changing_packing(self):
        with tempfile.TemporaryDirectory() as directory:
            config=Config(max_num_seqs=32)
            config.repository.path=directory
            path=Path(directory)/'config.json'
            hardware={'gpus':[gpu(0,'8.9',49152)]}
            for method in ('awq','gptq'):
                path.write_text(json.dumps({'quantization_config':{'quant_method':method,'bits':4,'group_size':128}}))
                plan=resolve(config,hardware)
                self.assertEqual(plan['profile'],'ada')
                self.assertEqual(plan['options']['max_num_batched_tokens'],8192)
                self.assertEqual(plan['int4_checkpoint']['method'],method)
                self.assertNotIn('--quantization',command(config,{},plan))
            for quant in ({'quant_method':'fp8'}, {'quant_method':'gptq','bits':8},
                          {'quant_method':'awq','bits':True}, {'quant_method':'unknown','bits':4}):
                path.write_text(json.dumps({'quantization_config':quant}))
                self.assertEqual(resolve(config,hardware)['profile'],'portable')
            path.write_text(json.dumps({'quantization_config':{'quant_method':'awq','bits':4}}))
            self.assertEqual(resolve(Config(repository=config.repository,performance_profile='portable'),hardware)['options'],{})

    def test_40_series_and_blackwell_families_are_distinct(self):
        for cap, expected in [("10.0", "blackwell_sm100"), ("12.0", "blackwell_sm120"), ("12.1", "blackwell_sm120")]:
            plan = resolve(Config(), {"gpus": [gpu(0, cap)]})
            self.assertEqual(plan["profile"], expected)
            self.assertEqual(plan["kernel_dispatch"], "rtx_gated_upstream_kernels" if cap in {"8.9", "12.0"} else "upstream_auto")
            self.assertEqual(plan["status"], "unmeasured_candidate")

    def test_other_cards_keep_upstream_policy(self):
        for cap in ("7.5", "8.0", "8.6", "9.0", "13.0"):
            config = Config(activation_dtype="auto")
            plan = resolve(config, {"gpus": [gpu(0, cap)]})
            self.assertEqual(plan["profile"], "portable")
            self.assertEqual(plan["options"], {})
            self.assertEqual(plan["problems"], [])

    def test_visible_device_order_prevents_wrong_card_target(self):
        h = {"gpus": [gpu(0, "12.0"), gpu(1, "8.9")], "cuda_visible_devices": "1,0"}
        self.assertEqual(resolve(Config(), h)["profile"], "portable")
        self.assertEqual(resolve(Config(tensor_parallel_size=2), h)["profile"], "portable")
        h["cuda_visible_devices"] = "GPU-test-1"
        self.assertEqual(selected_devices(h)[0]["index"], 1)
        h["cuda_visible_devices"] = "MIG-unknown"
        self.assertEqual(selected_devices(h), [])

    def test_explicit_wrong_architecture_never_forces_kernel(self):
        plan = resolve(Config(performance_profile="blackwell_sm100"), {"gpus": [gpu(0, "12.0")]})
        self.assertTrue(plan["problems"])
        self.assertEqual(plan["options"], {})

    def test_manual_overrides_and_baseline_are_reviewable(self):
        c = Config(performance_profile="portable", chunked_prefill=True, max_num_batched_tokens=1024)
        plan = resolve(c, {"gpus": [gpu(0, "12.0")]})
        cmd = command(c, {}, plan)
        self.assertIn("--enable-chunked-prefill", cmd)
        self.assertIn("--max-num-batched-tokens", cmd)
        self.assertNotIn("--quantization", cmd)
        self.assertNotIn("--moe-backend", cmd)
        self.assertIn("--no-enable-log-requests", cmd)
        grid = tuning_grid(Config(), {"gpus": [gpu(0, "8.9")]})
        self.assertEqual(grid["candidates"][0]["settings"]["performance_profile"], "portable")
        self.assertEqual(grid["status"], "requires_real_runs")

    def test_invalid_prefill_and_old_bf16_are_reported(self):
        c = Config(chunked_prefill=False, max_num_batched_tokens=100)
        self.assertTrue(resolve(c, {"gpus": [gpu(0, "8.9")]} )["problems"])
        self.assertTrue(resolve(Config(), {"gpus": [gpu(0, "7.5")]} )["problems"])

    def test_native_safety_uses_middleware_no_classifier_url(self):
        c = Config(safety_backend="decider_08", retention="data_retention")
        cmd = command(c, {}, resolve(c, {"gpus": []}))
        self.assertIn("budian.local_safety.LocalSafetyMiddleware", cmd)
        with self.assertRaises(ValueError):
            Config(safety_url="http://127.0.0.1:1234/classify").validate()

    def test_undeclared_models_keep_the_previous_execution_signature(self):
        plan = resolve(Config(), {"gpus": [gpu(0, "8.9")]})
        for name in ("model_type", "hybrid_attention", "kv_geometry"):
            self.assertNotIn(name, plan)
        # Without a declared target the explicit attention backend is still passed.
        c = Config(attention_backend="TRITON_ATTN", performance_profile="portable")
        self.assertEqual(resolve(c, {"gpus": []})["options"]["attention_backend"], "TRITON_ATTN")

    def test_declared_moe_target_adds_search_points_without_changing_portable_baseline(self):
        from test_qwen4_serve import qwen4_service_config
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model")
            grid = tuning_grid(config, {"gpus": []})
            ids = [case["id"] for case in grid["candidates"]]
            self.assertEqual(ids[0], "upstream-baseline")
            for size in (4096, 8192, 16384):
                self.assertIn(f"moe-search-batch-{size}", ids)
            self.assertEqual([case.get("search_point") for case in grid["candidates"]
                              if case["id"].startswith("moe-search")], [True, True, True])
            # An undeclared model still gets only the baseline candidate.
            plain = tuning_grid(Config(), {"gpus": []})
            self.assertEqual([case["id"] for case in plain["candidates"]], ["upstream-baseline"])

    def test_adaptive_mtp_grid_contains_only_compatible_candidates(self):
        from dataclasses import replace
        hardware = {"gpus": [gpu(0, "12.0")]}
        config = Config(mtp_enabled=True)
        grid = tuning_grid(config, hardware)
        self.assertNotIn("eager-control", [case["id"] for case in grid["candidates"]])
        for case in grid["candidates"]:
            candidate = replace(config, **case["settings"]).validate()
            self.assertTrue(candidate.mtp_adaptive_verification)
        config.mtp_adaptive_verification = False
        self.assertIn("eager-control", [case["id"] for case in tuning_grid(config, hardware)["candidates"]])

class Qwen4AdaptiveMoeBackendTests(unittest.TestCase):
    """Adaptive MoE backend choices are hardware-derived, never invented."""

    def config(self, **fields):
        config = Config(**fields)
        config.repository.repo_id = "Qwen/Qwen4-35B-A3B"
        return config

    def test_detected_hardware_selects_the_target_backend(self):
        sm100 = resolve(self.config(), {"gpus": [gpu(0, "10.0", 180000)]})
        self.assertEqual(sm100["options"]["moe_backend"], "deep_gemm_mega_moe")
        self.assertEqual(sm100["moe_backend"]["verification"], "pending_verification")
        nvfp4 = resolve(self.config(quantization_override={"moe": "nvfp4_per_token"}),
                        {"gpus": [gpu(0, "12.0", 48000)]})
        self.assertEqual(nvfp4["options"]["moe_backend"], "b12x")
        mxfp4 = resolve(self.config(quantization_override={"moe": "mxfp4"}),
                        {"gpus": [gpu(0, "12.1", 48000)]})
        self.assertEqual(mxfp4["options"]["moe_backend"], "b12x")
        ada = resolve(self.config(quantization_override={"moe": "nvfp4_per_token"}),
                      {"gpus": [gpu(0, "8.9", 48000)]})
        self.assertEqual(ada["options"], {})
        self.assertNotIn("moe_backend", ada)
        self.assertEqual(ada["kernel_dispatch"], "upstream_auto")

    def test_explicit_backend_is_never_overwritten(self):
        for capability in ("10.0", "12.0", "8.9"):
            plan = resolve(self.config(moe_backend="triton"),
                           {"gpus": [gpu(0, capability, 48000)]})
            self.assertEqual(plan["options"]["moe_backend"], "triton")
            self.assertEqual(plan["moe_backend"]["source"], "config")
            self.assertEqual(plan["kernel_dispatch"], "explicit_override_requires_validation")
