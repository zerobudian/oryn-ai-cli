"""Run selector control flow against synthetic backend contracts, never GPU kernels."""
import ast
import copy
import os
from pathlib import Path
import types
import unittest

from budian.rtx_policy import kernel_candidates


def load_function(filename, name, namespace):
    tree = ast.parse((Path(__file__).resolve().parents[1] / "budian" / filename).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    # Only replace dependency imports; execute the checked-in selector itself.
    function.body = [n for n in function.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=[function], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


class RtxKernelTests(unittest.TestCase):
    def linear_method(self, selected):
        class Base:
            def create_weights(self, layer):
                self.kernel = "original-upstream"
                layer._input_quant_key = "original-cutlass-key"

        def expose(layer, kernel):
            key = kernel.input_quant_key()
            if key is not None:
                layer._input_quant_key = key

        namespace = {"ModelOptLinearMethod": Base,
                     "register_weight_loader_v2_supported_method": lambda cls: cls,
                     "active_capability": lambda: "12.0",
                     "Mxfp8LinearLayerConfig": lambda **kwargs: kwargs,
                     "choose_kernel": lambda cap, cfg: (selected, {"candidate": "test"}),
                     "expose_input_quant_key": expose}
        path = Path(__file__).resolve().parents[1] / "budian" / "rtx_vllm_linear.py"
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == "ModelOptRtxMxfp8LinearMethod")
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        return namespace[node.name]()

    def test_linear_replacement_clears_stale_fusion_key(self):
        layer = types.SimpleNamespace(weight=types.SimpleNamespace(shape=(128, 256)))
        kernel = types.SimpleNamespace(input_quant_key=lambda: None)
        method = self.linear_method(kernel)
        method.create_weights(layer)
        self.assertIs(method.kernel, kernel)
        self.assertFalse(hasattr(layer, "_input_quant_key"))
        self.assertFalse(method.supports_pre_processed_weights)
        kernel = types.SimpleNamespace(input_quant_key=lambda: "new-kernel-key")
        self.linear_method(kernel).create_weights(layer)
        self.assertEqual(layer._input_quant_key, "new-kernel-key")

    def test_linear_failed_selection_and_bmm_keep_upstream_fusion_contract(self):
        for bmm, selected in ((False, None), (True, object())):
            layer = types.SimpleNamespace(weight=types.SimpleNamespace(shape=(128, 256)), is_bmm=bmm)
            method = self.linear_method(selected)
            method.create_weights(layer)
            self.assertEqual(method.kernel, "original-upstream")
            self.assertEqual(layer._input_quant_key, "original-cutlass-key")

    def linear(self, availability, disabled=()):
        def backend(name):
            class Kernel:
                @classmethod
                def is_supported(cls):
                    return availability.get(name, False), "synthetic unavailable"
                @classmethod
                def can_implement(cls, config):
                    return config[0] % 32 == 0, "synthetic shape mismatch"
                def __init__(self, config):
                    self.name, self.config = name, config
            Kernel.__name__ = name
            return Kernel
        namespace = {"envs": types.SimpleNamespace(VLLM_DISABLED_KERNELS=disabled), "kernel_candidates": kernel_candidates,
                     "MarlinMxfp8LinearKernel": backend("marlin"), "B12xMxfp8LinearKernel": backend("b12x"),
                     "FlashInferCutlassMxfp8LinearKernel": backend("flashinfer_cutlass")}
        return load_function("rtx_vllm_linear.py", "choose_kernel", namespace)

    def test_sm120_prefers_native_but_sm89_keeps_w8a16(self):
        choose = self.linear({"b12x": True, "flashinfer_cutlass": True, "marlin": True})
        self.assertEqual(choose("12.0", (128, 256))[0].name, "b12x")
        self.assertEqual(choose("8.9", (128, 256))[0].name, "marlin")

    def test_unavailable_disabled_and_bad_shape_keep_safe_fallbacks(self):
        choose = self.linear({"b12x": True, "flashinfer_cutlass": True, "marlin": True}, disabled=["b12x"])
        kernel, report = choose("12.0", (128, 256))
        self.assertEqual(kernel.name, "flashinfer_cutlass")
        self.assertIn("disabled", report["fallback_attempts"][0]["reason"])
        self.assertIsNone(choose("12.0", (127, 256))[0])
        self.assertIsNone(choose("10.0", (128, 256))[0])

    def moe(self, supported, crash=False, *, gfx942_symbol=True, gfx942_enabled=False):
        reports = []
        class Experts:
            @staticmethod
            def is_supported_config(cls, config, weight_key, activation_key, activation_format):
                reports.append((config.moe_backend, activation_key))
                return supported.get(cls.name, False), "synthetic shape/device rejection"
        def classes(backend):
            return [type(backend, (Experts,), {"name": backend})]
        class Method:
            def __init__(self, config):
                if crash:
                    raise RuntimeError("synthetic CUDA OOM must propagate")
                self.moe = config
                self.is_k3_situ_aiter = False
                # New upstream removed the gfx942 INT4 flag entirely; old
                # upstream set both attributes.
                if gfx942_symbol:
                    self.is_k3_situ_int4_gfx942 = gfx942_enabled
                self.mxfp4_backend = "alias-constructor-default"
        enums = types.SimpleNamespace(BATCHED_MARLIN="batched_marlin", MARLIN="marlin", B12X_MXFP4_BF16="b12x_bf16",
                                      FLASHINFER_CUTLASS_MXFP4_BF16="flashinfer_cutlass_bf16")
        namespace = {"active_capability": lambda: "12.0", "copy": copy, "kernel_candidates": kernel_candidates,
                     "envs": types.SimpleNamespace(VLLM_DISABLED_KERNELS=[]), "Mxfp4MoeBackend": enums,
                     "backend_to_kernel_cls": classes, "Mxfp4MoEMethod": Method, "kMxfp4Static": "synthetic-mx4",
                     "INT4_GFX942_SYMBOL": "is_k3_situ_int4_gfx942",
                     "mk": types.SimpleNamespace(FusedMoEActivationFormat=types.SimpleNamespace(BatchedExperts="batched", Standard="standard"))}
        namespace["int4_gfx942_state"] = load_function("rtx_kernels.py", "int4_gfx942_state", namespace)
        select = load_function("rtx_kernels.py", "make_mxfp4_method", namespace)
        moe = types.SimpleNamespace(moe_backend="auto", is_lora_enabled=False,
                                    moe_parallel_config=types.SimpleNamespace(use_batched_activation_format=False))
        return select, moe, reports

    def test_moe_preserves_bf16_activation_and_does_not_mutate_shared_config(self):
        select, moe, reports = self.moe({"b12x_bf16": True})
        result = select(moe)
        self.assertEqual(result.mxfp4_backend, "b12x_bf16")
        self.assertEqual(result.moe.moe_backend, "b12x")
        self.assertEqual(moe.moe_backend, "auto")
        self.assertIsNone(reports[0][1])
        self.assertEqual(result.budian_architecture_selection["activation"], "BF16")
        self.assertFalse(result.supports_pre_processed_weights)

    def test_moe_rejections_fall_back_but_manual_backend_and_live_lora_stay_original(self):
        select, moe, reports = self.moe({"marlin": True})
        result = select(moe)
        self.assertEqual(result.mxfp4_backend, "marlin")
        self.assertEqual(len(result.budian_architecture_selection["fallback_attempts"]), 2)
        moe.moe_backend = "operator_override"
        self.assertIsNone(select(moe))
        moe.moe_backend, moe.is_lora_enabled = "auto", True
        self.assertIsNone(select(moe))

    def test_real_cuda_errors_are_not_swallowed_as_unsupported(self):
        select, moe, reports = self.moe({"b12x_bf16": True}, crash=True)
        with self.assertRaises(RuntimeError):
            select(moe)

    def test_new_engine_without_gfx942_symbol_degrades_with_reason(self):
        # Current upstream removed Mxfp4MoEMethod.is_k3_situ_int4_gfx942; the
        # selector must not raise AttributeError and must report the removal
        # instead of pretending the INT4 GFX942 fast path is available.
        select, moe, reports = self.moe({"b12x_bf16": True}, gfx942_symbol=False)
        result = select(moe)
        self.assertIsNotNone(result)
        self.assertEqual(result.mxfp4_backend, "b12x_bf16")
        compat = result.budian_architecture_selection["upstream_compat"]
        self.assertEqual(compat["symbol"], "is_k3_situ_int4_gfx942")
        self.assertEqual(compat["reason"], "upstream_symbol_removed")

    def test_upstream_gfx942_int4_flag_still_vetoes_when_declared(self):
        select, moe, reports = self.moe({"b12x_bf16": True}, gfx942_enabled=True)
        self.assertIsNone(select(moe))

    def test_symbol_probe_matches_old_and_new_upstream_text(self):
        def package_root(value):
            root = Path(value)
            return root / 'vllm' if (root / 'vllm').is_dir() else root
        old_file = (package_root(os.environ.get('ORYN_VLLM_OLD_SOURCE', '/nonexistent'))
                    / 'model_executor/layers/quantization/mxfp4.py')
        new_file = (package_root(os.environ.get('ORYN_VLLM_SOURCE', '/nonexistent'))
                    / 'model_executor/layers/quantization/mxfp4.py')
        if not (old_file.is_file() and new_file.is_file()):
            self.skipTest('old/new upstream snapshot text unavailable')
        old_text, new_text = old_file.read_text(), new_file.read_text()
        self.assertIn('is_k3_situ_int4_gfx942', old_text)
        self.assertNotIn('is_k3_situ_int4_gfx942', new_text)
        probe = load_function("rtx_kernels.py", "int4_gfx942_state",
                              {"INT4_GFX942_SYMBOL": "is_k3_situ_int4_gfx942"})
        self.assertEqual(probe(types.SimpleNamespace(is_k3_situ_int4_gfx942=False)),
                         {"present": True, "enabled": False, "reason": None})
        self.assertTrue(probe(types.SimpleNamespace(is_k3_situ_int4_gfx942=True))["enabled"])
        self.assertEqual(probe(types.SimpleNamespace(is_k3_situ_aiter=False)),
                         {"present": False, "enabled": None, "reason": "upstream_symbol_removed"})
        # Old-tree text keeps the previous branch; new-tree text takes the
        # explicit degradation path while ordinary MXFP4 selection continues.
        for symbol_present in ('is_k3_situ_int4_gfx942' in old_text, 'is_k3_situ_int4_gfx942' in new_text):
            select, moe, _ = self.moe({"b12x_bf16": True}, gfx942_symbol=symbol_present)
            result = select(moe)
            self.assertIsNotNone(result)
            if symbol_present:
                self.assertNotIn("upstream_compat", result.budian_architecture_selection)
            else:
                self.assertEqual(result.budian_architecture_selection["upstream_compat"]["reason"],
                                 "upstream_symbol_removed")
