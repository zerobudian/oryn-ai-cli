"""Dispatch contract tests with synthetic upstream classes, no GPU execution."""
import ast
from pathlib import Path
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
