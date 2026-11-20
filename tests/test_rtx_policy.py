"""Architecture gates and unchanged-platform regression, no GPU speed claims."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from budian.config import Config
from budian.optimization import resolve, tuning_grid
from budian.rtx_policy import defaults, eligible, kernel_candidates, runtime_environment
from budian.runtime import command
from test_optimization import gpu


class RtxPolicyTests(unittest.TestCase):
    def test_modified_vram_is_detected_not_inferred_from_product_name(self):
        rows = [("8.9", 16, 2048), ("8.9", 32, 4096), ("8.9", 24, 4096), ("8.9", 48, 8192),
                ("12.0", 32, 4096), ("12.0", 48, 8192), ("12.0", 72, 8192), ("12.0", 96, 16384)]
        for cap, gib, budget in rows:
            device = gpu(0, cap, gib * 1024, "same modified GPU name")
            plan = resolve(Config(performance_profile="ada" if cap == "8.9" else "auto"), {"gpus": [device]})
            self.assertEqual(plan["options"]["max_num_batched_tokens"], budget)
            self.assertEqual(plan["options"]["cudagraph_capture_sizes"], [1, 2, 4])
        reported = gpu(0, "12.0", 48 * 1024 - 512, "driver-reserved 48GB card")
        self.assertEqual(resolve(Config(), {"gpus": [reported]})["options"]["max_num_batched_tokens"], 8192)

    def test_long_context_budget_and_mtp_graph_shapes(self):
        c = Config(max_model_len=131072, max_num_seqs=32, mtp_enabled=True, mtp_draft_tokens=2)
        plan = resolve(c, {"gpus": [gpu(0, "12.0", 96*1024)]})
        self.assertEqual(plan["options"]["max_num_batched_tokens"], 4096)
        self.assertEqual(plan["options"]["cudagraph_capture_sizes"], [3, 6, 12, 24, 48, 96])
        self.assertIn("--cudagraph-capture-sizes", command(c, {}, plan))

    def test_eager_and_user_overrides_remain_authoritative(self):
        c = Config(enforce_eager=True, max_num_batched_tokens=1024)
        options = resolve(c, {"gpus": [gpu(0, "8.9")]})["options"]
        self.assertNotIn("cudagraph_capture_sizes", options)
        self.assertEqual(options["max_num_batched_tokens"], 1024)
        c = Config(cudagraph_capture_sizes=[1, 3, 4])
        self.assertEqual(resolve(c, {"gpus": [gpu(0, "12.0")]})["options"]["cudagraph_capture_sizes"], [1, 3, 4])

    def test_opt_out_restores_original_ada_settings(self):
        c = Config(rtx_architecture_optimization=False, performance_profile="ada")
        plan = resolve(c, {"gpus": [gpu(0, "8.9", 48*1024)]})
        self.assertEqual(plan["options"], {"chunked_prefill": True, "max_num_batched_tokens": 4096})
        self.assertEqual(plan["kernel_dispatch"], "upstream_auto")
        self.assertNotIn("rtx_kernel_policy", plan)

    def test_non_targets_and_mixed_devices_receive_no_new_policy(self):
        for cap in ("7.5", "8.0", "8.6", "9.0", "10.0", "10.1", "10.3", "12.1", "13.0"):
            c = Config(activation_dtype="auto")
            hardware = {"gpus": [gpu(0, cap, 96*1024)]}
            before = copy.deepcopy(hardware)
            plan = resolve(c, hardware)
            self.assertEqual(hardware, before)
            self.assertEqual(defaults(c, hardware["gpus"]), {})
            self.assertEqual(kernel_candidates(cap, "mxfp4_moe"), ())
            self.assertNotIn("rtx_kernel_policy", plan)
            self.assertNotIn("cudagraph_capture_sizes", plan["options"])
        devices = [gpu(0, "8.9"), gpu(1, "12.0")]
        self.assertFalse(eligible(devices))
        self.assertEqual(resolve(Config(tensor_parallel_size=2), {"gpus": devices})["profile"], "portable")

    def test_native_candidate_lists_are_architecture_specific(self):
        self.assertEqual(kernel_candidates("8.9", "mxfp4_moe"), ("marlin",))
        self.assertEqual(kernel_candidates("12.0", "mxfp8_linear")[0], "b12x")
        self.assertNotIn("tcgen05", str(kernel_candidates("12.0", "mxfp4_moe")))

    def test_environment_scope_and_mixed_cohort_disable_kernel_overrides(self):
        config = Config(tensor_parallel_size=2)
        plan = resolve(config, {"gpus": [gpu(0, "8.9"), gpu(1, "12.0")]})
        self.assertEqual(runtime_environment(config, plan), {"BUDIAN_RTX_OPTIMIZATION": "off"})
        config = Config()
        plan = resolve(config, {"gpus": [gpu(0, "12.0")]})
        self.assertEqual(runtime_environment(config, plan), {"BUDIAN_RTX_COHORT_CAPABILITY": "12.0"})
        config.rtx_architecture_optimization = False
        self.assertEqual(runtime_environment(config, plan), {"BUDIAN_RTX_OPTIMIZATION": "off"})

    def test_other_architecture_snapshots_are_identical_to_030(self):
        cases = json.loads((Path(__file__).with_name("rtx_non_target_baseline.json")).read_text())
        for case in cases:
            c = Config(**case["config"])
            # Hold the old global cache setting fixed while comparing GPU policy.
            c.kv_retention_enabled = '--enable-prefix-caching' in case['command']
            # Compare identical inputs: the new empty repository placeholder
            # is unrelated to the preserved GPU scheduling/argv baseline.
            c.repository.path = case["command"][case["command"].index("--model") + 1]
            self.assertEqual(resolve(c, case["hardware"]), case["result"])
            self.assertEqual(tuning_grid(c, case["hardware"]), case["tuning_grid"])
            cmd = command(c, {}, case["result"])
            cmd[0] = "<python>"
            self.assertEqual(cmd, case["command"])

    def test_runtime_kernel_gate_returns_before_importing_upstream_on_other_cards(self):
        from budian.rtx_kernels import active_capability, make_mxfp8_method, make_mxfp4_method
        with patch("budian.rtx_kernels.worker_capability", return_value=None):
            self.assertIsNone(active_capability())
            self.assertIsNone(make_mxfp8_method(None, "test"))
            self.assertIsNone(make_mxfp4_method(None))
