"""Dispatch contract tests with synthetic upstream classes, no GPU execution."""
import ast
import json
from pathlib import Path
import tempfile
import types
import unittest

from budian.vllm_plugin import validate_groups


class PluginDispatchTests(unittest.TestCase):
    def make_config(self):
        source = Path(__file__).resolve().parents[1] / "budian/vllm_quant.py"
        tree = ast.parse(source.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        self.assertEqual(node.name, "BudianMixedConfig")
        class Base: pass
        class Linear: pass
        class Attention: pass
        class Head: pass
        class Expert:
            moe_config = "synthetic-moe-config"
        def factory(label):
            return lambda *args, **kwargs: (label, args, kwargs)
        namespace = {"__name__": "budian.vllm_quant", "__package__": "budian", "QuantizationConfig": Base, "validate_groups": validate_groups,
                     "ModelOptMxFp8Config": factory("mx8-config"), "Fp8Config": factory("kv-config"),
                     "LinearBase": Linear, "ParallelLMHead": Head, "Attention": Attention, "RoutedExperts": Expert,
                     "Mxfp4MoEMethod": factory("mx4-experts"), "ModelOptMxFp8FusedMoE": factory("mx8-experts"),
                     "UnquantizedFusedMoEMethod": factory("bf16-experts"), "UnquantizedLinearMethod": factory("bf16-linear"),
                     "Fp8KVCacheMethod": factory("kv-independent"), "build_linear_method": factory("mx8-linear"),
                     "torch": types.SimpleNamespace(bfloat16="bf16")}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        config = namespace["BudianMixedConfig"]({"schema": 1, "runtime_groups": {
            "experts4": {"format": "MXFP4"}, "experts8": {"format": "MXFP8"}, "attention_q": {"format": "MXFP8"}}})
        return config, Linear, Attention, Expert

    def test_native_dispatch_and_unquantized_fallback(self):
        c, Linear, Attention, Expert = self.make_config()
        for layer, prefix, expected in ((Expert(), "experts4", "mx4-experts"), (Expert(), "experts8", "mx8-experts"),
                                         (Expert(), "unmapped", "bf16-experts"), (Linear(), "attention_q", "mx8-linear"),
                                         (Linear(), "unmapped", "bf16-linear"), (Attention(), "attention", "kv-independent")):
            self.assertEqual(c.get_quant_method(layer, prefix)[0], expected)
        with self.assertRaises(ValueError):
            c.get_quant_method(Linear(), "experts4")
        with self.assertRaises(ValueError):
            c.get_quant_method(object(), "attention_q")

    def test_budian_mx_route_is_not_offered_for_the_qwen4_target(self):
        c, Linear, Attention, Expert = self.make_config()
        self.assertEqual(c.model_support('qwen4_moe'),
                         {"supported": False,
                          "reason": "budian_mx_route_not_applicable_to_qwen4",
                          "pending_verification": False})
        self.assertEqual(c.model_support('qwen4_moe_text')["supported"], False)
        self.assertTrue(c.model_support('qwen3_5_text')["supported"])


def load_function(filename, name, namespace):
    """Execute one checked-in function with synthetic dependencies (no GPU)."""
    source = Path(__file__).resolve().parents[1] / "budian" / filename
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    function.body = [n for n in function.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


class Qwen4LinearRouteTests(unittest.TestCase):
    def test_rtx_mxfp8_linear_route_does_not_claim_qwen4_4bit_coverage(self):
        support = load_function("rtx_vllm_linear.py", "qwen4_linear_support", {})
        w4a16 = support("W4A16", "12.0")
        self.assertFalse(w4a16["supported"])
        self.assertEqual(w4a16["reason"], "rtx_mxfp8_linear_route_only_covers_mxfp8_weights")
        self.assertTrue(w4a16["pending_verification"])
        mxfp8 = support("MXFP8", "12.0")
        self.assertTrue(mxfp8["supported"])
        self.assertTrue(mxfp8["pending_verification"])
        self.assertFalse(support("MXFP8", "8.0")["supported"])


class QuantizationMetadataTests(unittest.TestCase):
    """Declared-format recognition only; no vLLM import and no GPU."""

    W4A16 = {"quant_method": "compressed-tensors", "format": "pack-quantized",
             "config_groups": {"group_0": {
                 "weights": {"type": "int", "num_bits": 4, "strategy": "group",
                             "group_size": 128, "symmetric": True},
                 "input_activations": None}}}
    W8A8 = {"quant_method": "compressed-tensors",
            "config_groups": {"group_0": {
                "weights": {"type": "int", "num_bits": 8, "strategy": "channel"},
                "input_activations": {"type": "int", "num_bits": 8, "strategy": "channel"}}}}
    MXFP4 = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized",
             "config_groups": {"group_0": {
                 "weights": {"type": "float", "num_bits": 4, "strategy": "tensor_group",
                             "group_size": 32, "symmetric": True}}}}
    NVFP4 = {"quant_method": "modelopt",
             "quantization": {"quant_algo": "NVFP4",
                              "quantized_layers": {"model.layers.0.mlp.experts.w13_weight": {
                                  "quant_algo": "NVFP4"}}}}
    FP8_BLOCK = {"quant_method": "fp8", "weight_block_size": [128, 128]}

    def test_declared_recognizes_qwen4_quantization_metadata(self):
        from budian.int4 import declared
        cases = ((self.W4A16, "W4A16", 4), (self.W8A8, "W8A8", 8),
                 (self.MXFP4, "MXFP4", 4), (self.NVFP4, "NVFP4", 4),
                 (self.FP8_BLOCK, "FP8_BLOCK", 8))
        for quant, fmt, bits in cases:
            with self.subTest(fmt=fmt):
                value = declared({"model_type": "qwen4_moe", "quantization_config": quant})
                self.assertEqual(value["format"], fmt)
                self.assertEqual(value["bits"], bits)
                self.assertFalse(value["verified"])
        # AWQ/GPTQ are declared INT4 but not a Qwen4 route.
        awq = declared({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}})
        self.assertEqual((awq["format"], awq["bits"], awq["method"]), ("INT4", 4, "awq"))
        # Online INT4 and unrecognized methods are not misreported as loadable.
        self.assertEqual(declared({"quantization_config": {
            "quant_method": "online", "moe": {"weight": "int4_per_group_32"}}})["format"], "INT4_ONLINE")
        self.assertIsNone(declared({"quantization_config": {"quant_method": "gguf"}}))
        self.assertIsNone(declared({}))

    def test_checkpoint_keeps_the_ada_gate_on_4_bit_only(self):
        import json
        import tempfile
        from budian.int4 import checkpoint
        for quant, expected in ((self.W4A16, "W4A16"), (self.NVFP4, "NVFP4"),
                                (self.MXFP4, "MXFP4")):
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "config.json").write_text(json.dumps(
                    {"model_type": "qwen4_moe", "quantization_config": quant}))
                value = checkpoint(directory)
                self.assertEqual(value["format"], expected)
                self.assertEqual(value["bits"], 4)
                self.assertFalse(value["verified"])
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text(json.dumps(
                {"quantization_config": self.W8A8}))
            self.assertIsNone(checkpoint(directory))  # 8-bit stays non-4-bit
        self.assertIsNone(checkpoint(""))
        self.assertIsNone(checkpoint("/definitely/missing"))

    def test_mixed_precision_groups_keep_weight_activation_pairs(self):
        from budian.int4 import classify
        w4 = {"weights": {"type": "int", "num_bits": 4, "strategy": "group", "group_size": 128},
              "input_activations": None}
        w8 = {"weights": {"type": "int", "num_bits": 8},
              "input_activations": {"type": "int", "num_bits": 8}}
        for groups in ({"w4": w4, "w8": w8}, {"w8": w8, "w4": w4}):
            result = classify({"quant_method": "compressed-tensors", "config_groups": groups})
            self.assertEqual((result["format"], result["activation_bits"]), ("W4A16", 16))

    def test_mixed_four_bit_activation_widths_do_not_invent_one_recipe(self):
        from budian.int4 import classify
        weight = {"type": "int", "num_bits": 4, "strategy": "group", "group_size": 128}
        groups = {"a16": {"weights": weight, "input_activations": None},
                  "a4": {"weights": weight, "input_activations": {"num_bits": 4}}}
        self.assertIsNone(classify({"quant_method": "compressed-tensors", "config_groups": groups}))

    def test_int4_w4a4_is_declared_but_not_claimed_as_a_supported_qwen4_route(self):
        from budian.int4 import classify, four_bit_route
        quant = {"quant_method": "compressed-tensors", "config_groups": {
            "experts": {"weights": {"type": "int", "num_bits": 4, "strategy": "group", "group_size": 128},
                        "input_activations": {"type": "int", "num_bits": 4}}}}
        metadata = classify(quant)
        self.assertEqual((metadata["format"], metadata["activation_bits"]), ("W4A4", 4))
        route = four_bit_route(metadata, "8.9")
        self.assertFalse(route["supported"])
        self.assertEqual(route["reason"], "qwen4_int4_w4a4_kernel_not_available_in_pinned_engine")

    def test_four_bit_float_activation_is_not_misclassified_as_integer_w4a4(self):
        from budian.int4 import classify
        quant = {"quant_method": "compressed-tensors", "config_groups": {
            "experts": {"weights": {"type": "int", "num_bits": 4, "strategy": "group", "group_size": 128},
                        "input_activations": {"type": "float", "num_bits": 4}}}}
        self.assertIsNone(classify(quant))

    def test_integer_group16_weights_are_not_misclassified_as_nvfp4(self):
        from budian.int4 import classify
        quant = {"quant_method": "compressed-tensors", "config_groups": {
            "experts": {"weights": {"type": "int", "num_bits": 4, "strategy": "tensor_group", "group_size": 16},
                        "input_activations": {"type": "int", "num_bits": 4}}}}
        self.assertEqual(classify(quant)["format"], "W4A4")


class FourBitRouteTests(unittest.TestCase):
    def route(self, fmt, capability, *, method=None, **kwargs):
        from budian.int4 import four_bit_route
        metadata = None if fmt is None else {"format": fmt, "method": method or "compressed-tensors", "bits": 4}
        return four_bit_route(metadata, capability, **kwargs)

    def test_ada_routes_are_marlin_w4a16_candidates_with_fp8_kv(self):
        value = self.route("W4A16", "8.9")
        self.assertTrue(value["supported"])
        self.assertTrue(value["pending_verification"])
        self.assertEqual(value["route"], "marlin_w4a16")
        self.assertEqual(value["engine_flags"][-2:], ["--kv-cache-dtype", "fp8"])
        nvfp4 = self.route("NVFP4", "8.9", method="modelopt")
        self.assertTrue(nvfp4["supported"])
        self.assertTrue(nvfp4["pending_verification"])
        # MXFP4 defaults to FP4 activations, which Ada does not have.
        self.assertFalse(self.route("MXFP4", "8.9")["supported"])
        self.assertEqual(self.route("MXFP4", "8.9")["reason"],
                         "ada_has_no_mxfp4_activation_backend")

    def test_sm120_uses_b12x_and_rejects_tp_or_expert_parallel(self):
        value = self.route("NVFP4", "12.0", method="modelopt")
        self.assertTrue(value["supported"])
        self.assertTrue(value["pending_verification"])
        self.assertEqual(value["route"], "b12x")
        self.assertIn("--moe-backend", value["engine_flags"])
        self.assertEqual(value["engine_flags"][value["engine_flags"].index("--moe-backend") + 1], "b12x")
        self.assertEqual(value["engine_flags"][-2:], ["--kv-cache-dtype", "nvfp4"])
        for kwargs in ({"tensor_parallel_size": 2}, {"expert_parallel": True}):
            rejected = self.route("NVFP4", "12.0", method="modelopt", **kwargs)
            self.assertFalse(rejected["supported"])
            self.assertEqual(rejected["reason"],
                             "b12x_requires_tensor_parallel_one_without_expert_parallel")
            self.assertFalse(rejected["pending_verification"])

    def test_sm90_and_sm100_take_megamoe_with_distinct_fp4_support(self):
        sm90 = self.route("MXFP4", "9.0")
        self.assertTrue(sm90["supported"])
        self.assertTrue(sm90["pending_verification"])
        self.assertIn("deep_gemm_mega_moe", sm90["engine_flags"])
        no_nvfp4 = self.route("NVFP4", "9.0", method="modelopt")
        self.assertFalse(no_nvfp4["supported"])
        self.assertEqual(no_nvfp4["reason"], "mega_moe_sm90_supports_mxfp4_and_block_fp8_only")
        sm100 = self.route("NVFP4", "10.0", method="modelopt")
        self.assertTrue(sm100["supported"])
        self.assertEqual(sm100["route"], "nvfp4_auto")
        self.assertNotIn("deep_gemm_mega_moe", sm100["engine_flags"])
        self.assertIn("nvfp4", sm100["engine_flags"])

    def test_unavailable_or_unsupported_routes_are_named_not_guessed(self):
        online_int4 = self.route("INT4_ONLINE", "8.9", method="online")
        self.assertFalse(online_int4["supported"])
        self.assertEqual(online_int4["reason"], "online_int4_requires_rocm")
        self.assertFalse(online_int4["pending_verification"])
        awq = self.route("INT4", "8.9", method="awq")
        self.assertFalse(awq["supported"])
        self.assertEqual(awq["reason"], "qwen4_exp_has_no_awq_gptq_adapter")
        self.assertTrue(awq["pending_verification"])
        missing = self.route(None, "12.0")
        self.assertFalse(missing["supported"])
        self.assertEqual(missing["reason"], "no_4bit_or_fp4_quantization_declared")
        self.assertFalse(self.route("W4A16", "8.0")["supported"])


class Qwen4NativeLoadingTests(unittest.TestCase):
    def write_config(self, root, **fields):
        import json
        document = {"architectures": ["Qwen4MoeForConditionalGeneration"],
                    "model_type": "qwen4_moe",
                    "text_config": {"model_type": "qwen4_moe_text"}}
        document.update(fields)
        (root / "config.json").write_text(json.dumps(document))

    @staticmethod
    def modelopt_layers():
        return {"model.layers.0.mlp.experts.w13_weight": {"quant_algo": "NVFP4"},
                "mtp.fc.weight": {"quant_algo": "NVFP4"},
                "model.ple.embedding.weight": {"quant_algo": "NVFP4"}}

    def test_qwen4_modelopt_nvfp4_exposes_ple_dtype_and_module_families(self):
        from budian.model import native_loading
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_config(root, text_config={
                "model_type": "qwen4_moe_text", "ple_embedding_dtype": "nvfp4"},
                quantization_config={"quant_method": "modelopt", "quantization": {
                    "quant_algo": "NVFP4", "quantized_layers": self.modelopt_layers()}})
            value = native_loading(root)
            self.assertEqual(value["format"], "NVFP4")
            self.assertEqual(value["loader"], "modelopt_fp4")
            self.assertTrue(value["supported"])
            self.assertTrue(value["pending_verification"])
            self.assertEqual(value["ple_embedding_dtype"], "nvfp4")
            self.assertEqual(value["qwen4_modules"], ["experts", "mtp", "ple"])

    def test_qwen4_compressed_tensors_w4a16_is_declared_but_pending(self):
        from budian.model import native_loading
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_config(root, quantization_config=QuantizationMetadataTests.W4A16)
            value = native_loading(root)
            self.assertEqual(value["format"], "W4A16")
            self.assertTrue(value["supported"])
            self.assertTrue(value["pending_verification"])
            self.assertFalse(value["explicit_loader_required"])

    def test_qwen4_awq_is_rejected_while_legacy_awq_is_unchanged(self):
        from budian.model import native_loading
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_config(root, quantization_config={
                "quant_method": "awq", "bits": 4, "group_size": 128})
            value = native_loading(root)
            self.assertFalse(value["supported"])
            self.assertEqual(value["reason"], "qwen4_exp_has_no_awq_gptq_adapter")
            self.assertEqual(value["status"], "rejected")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({
                "model_type": "custom_legacy",
                "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}}))
            self.assertIsNone(native_loading(root))  # legacy behaviour preserved

    def test_qwen4_sidecar_modelopt_still_marks_the_explicit_loader(self):
        from budian.model import native_loading
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_config(root)
            (root / "hf_quant_config.json").write_text(json.dumps({
                "producer": {"name": "modelopt"},
                "quantization": {"quant_algo": "NVFP4",
                                 "quantized_layers": self.modelopt_layers()}}))
            value = native_loading(root)
            self.assertEqual(value["source"], "hf_quant_config.json")
            self.assertTrue(value["explicit_loader_required"])
            self.assertTrue(value["pending_verification"])
