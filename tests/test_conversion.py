"""Actual CPU arithmetic and file roundtrips, not a main model/GPU claim."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from budian.conversion import template

NUMERIC = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("safetensors") is not None


class PackedSourceTests(unittest.TestCase):
    def test_unlabelled_packed_tensor_is_rejected_before_recipe_generation(self):
        import struct
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture(root)
            header=json.dumps({'model.layers.0.q_proj.qweight':{
                'dtype':'I32','shape':[1],'data_offsets':[0,4]}}).encode()
            (root/'model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+b'\x00'*4)
            with self.assertRaisesRegex(ValueError,'packed integer'):
                template(root)

    def test_declared_int4_export_cannot_lose_quantization_metadata_in_mx_conversion(self):
        from test_core import fixture
        from budian.conversion import convert
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'base';root.mkdir();fixture(root)
            config_path=root/'config.json'
            config=json.loads(config_path.read_text())
            for method in ('awq','gptq'):
                config['quantization_config']={'quant_method':method,'bits':4,'group_size':128}
                config_path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError,'native loader'):
                    template(root)
                destination=Path(directory)/'output'
                with self.assertRaisesRegex(ValueError,'native loader'):
                    convert(root,{},destination)
                self.assertFalse(destination.exists())


@unittest.skipUnless(NUMERIC, "install conversion extra for CPU numeric tests")
class ConversionTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch

    def test_chunked_mx_metrics_match_full_fp64_reference_across_boundaries(self):
        from budian.conversion import quantize_mx, dequantize_mx, roundtrip_error
        t = self.torch
        source = t.linspace(-13, 13, 192).reshape(3, 64)
        for kind in ('MXFP4', 'MXFP8'):
            quantized, scales = quantize_mx(source, kind)
            reconstructed = dequantize_mx(quantized, scales, kind)
            difference = reconstructed.double() - source.double()
            for chunk in (1, 31, 64, 1000):
                result = roundtrip_error(source, reconstructed, chunk)
                self.assertEqual(result['max_abs'], difference.abs().max().item())
                self.assertAlmostEqual(result['rmse'], difference.square().mean().sqrt().item(), places=14)

    def test_chunked_mx_metrics_reject_nonfinite_values_in_late_chunks(self):
        from budian.conversion import roundtrip_error
        t = self.torch
        source = t.zeros(64)
        reconstructed = source.clone()
        reconstructed[-1] = float('inf')
        with self.assertRaisesRegex(ValueError, 'nonfinite MX roundtrip'):
            roundtrip_error(source, reconstructed, 7)
        for chunk in (0, True, -1):
            with self.assertRaises(ValueError):
                roundtrip_error(source, source, chunk)

    def test_mxfp4_known_codes_and_even_ties(self):
        from budian.conversion import quantize_mx, dequantize_mx
        t = self.torch
        row = t.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -6, .25, .75, 1.25, 1.75, 2.5, 3.5] * 2).reshape(1, 32)
        packed, scales = quantize_mx(row, "MXFP4")
        self.assertEqual(scales.tolist(), [[127]])
        self.assertEqual(packed[0, :5].tolist(), [0x10, 0x32, 0x54, 0x76, 0xf9])
        decoded = dequantize_mx(packed, scales, "MXFP4")
        self.assertEqual(decoded[0, 10:16].tolist(), [0., 1., 1., 2., 2., 4.])

    def test_mxfp8_matches_upstream_formula_and_scale(self):
        from budian.conversion import quantize_mx, dequantize_mx
        t = self.torch
        x = t.linspace(-15, 15, 128).reshape(2, 64)
        q, s = quantize_mx(x, "MXFP8")
        amax = x.reshape(2, 2, 32).abs().amax(-1)
        expected = (t.ceil(t.log2(amax / 448)) + 127).clamp(0, 254).to(t.uint8)
        self.assertTrue(t.equal(s, expected))
        y = dequantize_mx(q, s, "MXFP8")
        self.assertLess((y - x).abs().max().item(), .51)

    def test_zero_nonfinite_and_bad_shapes(self):
        from budian.conversion import quantize_mx, dequantize_mx
        t = self.torch
        for kind in ("MXFP4", "MXFP8"):
            x = t.zeros(2, 32)
            q, s = quantize_mx(x, kind)
            self.assertTrue(t.equal(dequantize_mx(q, s, kind), x))
            with self.assertRaises(ValueError):
                quantize_mx(t.full((2, 32), float("nan")), kind)
            with self.assertRaises(ValueError):
                quantize_mx(t.zeros(2, 31), kind)
            with self.assertRaises(ValueError):
                dequantize_mx(q, s.fill_(255), kind)

    def test_lora_rslora_dora_and_transpose(self):
        from budian.conversion import merge_update
        t = self.torch
        w, a, b = t.ones(3, 4), t.ones(2, 4), t.ones(3, 2)
        update = {"rank": 2, "alpha": 4}
        self.assertTrue(t.equal(merge_update(w, a, b, update), t.full((3, 4), 5.)))
        rs = merge_update(w, a, b, {**update, "rs": True})
        t.testing.assert_close(rs, w + (b @ a) * (4 / 2**.5))
        dora = merge_update(w, a, b, update, t.tensor([2., 4., 6.]))
        t.testing.assert_close(t.linalg.vector_norm(dora, dim=1), t.tensor([2., 4., 6.]))
        transposed = merge_update(w.T, a, b, {**update, "transpose": True})
        t.testing.assert_close(transposed, t.full((4, 3), 5.))

    def test_fp8_block_scale_is_explicit(self):
        from budian.conversion import dequantize_source
        t = self.torch
        x = t.ones(3, 4).to(t.float8_e4m3fn)
        scales = t.tensor([[2., 4.], [8., 16.]])
        spec = {"format": "FP8", "scale": "s", "layout": "block", "block": [2, 2], "operation": "multiply"}
        y = dequantize_source(x, spec, lambda n: scales)
        t.testing.assert_close(y, t.tensor([[2., 2., 4., 4.], [2., 2., 4., 4.], [8., 8., 16., 16.]]))
        with self.assertRaises(ValueError):
            dequantize_source(x, {**spec, "operation": "guess"}, lambda n: scales)

    def checkpoint(self, root, weights):
        from safetensors.torch import save_file
        root.mkdir()
        (root / "config.json").write_text(json.dumps({"model_type": "synthetic", "max_position_embeddings": 131072}))
        save_file(weights, str(root / "model.safetensors"))

    def test_full_merge_mx_files_manifest_and_rejection(self):
        from safetensors.torch import load_file, save_file
        from budian.conversion import convert, adapter_fingerprint, dequantize_mx
        t = self.torch
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base, adapter, output = root / "base", root / "adapter", root / "output"
            name = "model.layers.0.mlp.experts.0.gate_proj.weight"
            self.checkpoint(base, {name: t.ones(2, 32)})
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 1}))
            save_file({"a": t.ones(1, 32), "b": t.ones(2, 1)}, str(adapter / "adapter_model.safetensors"))
            recipe = template(base)
            recipe["adapter_fingerprints"] = [adapter_fingerprint(adapter)]
            recipe["tensors"][name] = {"target": "MXFP4", "updates": [{"adapter": 0, "a": "a", "b": "b", "rank": 1, "alpha": 1}]}
            recipe["runtime_groups"] = {"model.layers.0.mlp.experts": {"format": "MXFP4", "weights": [name]}}
            result = convert(base, recipe, output, [adapter])
            index = json.loads((output / "model.safetensors.index.json").read_text())
            weights = load_file(str(output / index["weight_map"][name]))
            y = dequantize_mx(weights[name], weights[name[:-7] + ".weight_scale"], "MXFP4")
            t.testing.assert_close(y, t.full((2, 32), 2.))
            self.assertEqual(result["kernel_status"], "not_executed")
            with self.assertRaises(ValueError):
                convert(base, recipe, output, [adapter])
            recipe["tensors"][name]["updates"] = []
            with self.assertRaisesRegex(ValueError, "adapter coverage"):
                convert(base, recipe, root / "bad", [adapter])
            self.assertFalse((root / "bad").exists())

    def test_fused_slice_and_explicit_layout_transform(self):
        from budian.conversion import transform, tensor_slice, merge_update
        t = self.torch
        value = t.zeros(6, 4)
        select = tensor_slice(value.shape, [[2, 4], [0, 4]])
        a = transform(t.ones(4, 1), [{"op": "permute", "dims": [1, 0]}])
        value[select] = merge_update(value[select], a, t.ones(2, 1), {"rank": 1, "alpha": 1})
        self.assertEqual(value.sum().item(), 8)
        with self.assertRaises(ValueError):
            tensor_slice(value.shape, [[-1, 6], [0, 4]])

    def test_mx_route_coverage_and_input_hash_binding(self):
        from budian.conversion import convert
        t = self.torch
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base"
            name = "model.q_proj.weight"
            self.checkpoint(base, {name: t.ones(2, 32)})
            recipe = template(base)
            recipe["tensors"][name]["target"] = "MXFP8"
            with self.assertRaisesRegex(ValueError, "runtime group"):
                convert(base, recipe, Path(d) / "bad")
            recipe["base_fingerprint"] = "wrong"
            with self.assertRaisesRegex(ValueError, "exact base"):
                convert(base, recipe, Path(d) / "bad")

    def test_conversion_copies_tokenizer_data_without_executable_prefix_files(self):
        from budian.conversion import convert
        t = self.torch
        with tempfile.TemporaryDirectory() as d:
            base, output = Path(d) / "base", Path(d) / "output"
            self.checkpoint(base, {"model.q_proj.weight": t.ones(2, 32)})
            expected = {"tokenizer.json": "{}", "tokenizer_config.json": "{}", "merges.txt": "# fixture",
                        "processor_config.json": "{}", "chat_template.jinja": "{{ messages }}"}
            excluded = {"tokenizer.py": "raise RuntimeError('must not copy')", "processor.py": "pass",
                        "tokenizer.cache": "opaque", "generation_config.sh": "exit 1"}
            for name, content in {**expected, **excluded}.items():
                (base / name).write_text(content)
            convert(base, template(base), output)
            for name, content in expected.items():
                self.assertEqual((output / name).read_text(), content)
            for name in excluded:
                self.assertFalse((output / name).exists())

    def test_packed_integer_weights_require_explicit_dequantization(self):
        from budian.conversion import convert, quantize_mx
        t = self.torch
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base"
            name, scale_name = "model.q_proj.weight", "model.q_proj.weight_scale"
            packed, scales = quantize_mx(t.ones(2, 32), "MXFP4")
            self.checkpoint(base, {name: packed, scale_name: scales})
            for target in ("preserve", "BF16"):
                recipe = template(base)
                recipe["tensors"][name]["target"] = target
                output = Path(d) / target
                with self.assertRaisesRegex(ValueError, "integer weight storage"):
                    convert(base, recipe, output)
                self.assertFalse(output.exists())
            recipe = template(base)
            recipe["tensors"][name] = {"target": "BF16", "dequant": {"format": "MXFP4", "scale": scale_name}}
            recipe["tensors"][scale_name]["target"] = "drop"
            output = Path(d) / "decoded"
            convert(base, recipe, output)
            from safetensors.torch import load_file
            index = json.loads((output / "model.safetensors.index.json").read_text())
            actual = load_file(str(output / index["weight_map"][name]))[name]
            t.testing.assert_close(actual, t.ones(2, 32, dtype=t.bfloat16))

    def test_publication_does_not_overwrite_an_existing_directory(self):
        from budian.conversion import publish_directory
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "src", Path(d) / "dst"
            src.mkdir()
            dst.mkdir()
            with self.assertRaises(ValueError):
                publish_directory(src, dst)
            self.assertTrue(src.is_dir())

    def test_nonfinite_mx_roundtrip_never_publishes_a_checkpoint(self):
        from budian.conversion import convert
        t = self.torch
        for kind in ("MXFP4", "MXFP8"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                base, output = root / "base", root / "output"
                name = "layer.weight"
                self.checkpoint(base, {name: t.full((2, 32), t.finfo(t.float32).max)})
                recipe = template(base)
                recipe["tensors"][name]["target"] = kind
                recipe["runtime_groups"] = {"layer": {"format": kind, "weights": [name]}}
                with self.assertRaisesRegex(ValueError, "nonfinite.*roundtrip"):
                    convert(base, recipe, output)
                self.assertFalse(output.exists())
                self.assertFalse(list(root.glob(".budian-convert-*")))

    def test_recipe_numeric_and_container_errors_are_explicit(self):
        from budian.conversion import validate_recipe
        tensors = {"layer.weight": {"shape": [2, 32]}}
        adapters = [{"a": {}, "b": {}}]
        update = {"adapter": 0, "a": "a", "b": "b", "rank": 1, "alpha": 1}
        for changes in ({"alpha": 10**400}, {"rank": 10**400}, {"a": []}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_recipe({"schema": 1, "tensors": {"layer.weight": {
                    "target": "BF16", "updates": [{**update, **changes}]}}}, tensors, adapters)

    def test_fnuz_and_scale_float8_sources_cannot_be_cast_without_dequantization(self):
        from budian.conversion import convert
        t = self.torch
        dtypes = [getattr(t, name) for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu") if hasattr(t, name)]
        for dtype in dtypes:
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                base, output = root / "base", root / "output"
                self.checkpoint(base, {"layer.weight": t.ones(2, 32).to(dtype)})
                recipe = template(base)
                recipe["tensors"]["layer.weight"]["target"] = "BF16"
                with self.assertRaisesRegex(ValueError, "explicit"):
                    convert(base, recipe, output)
                self.assertFalse(output.exists())

    def test_empty_adapter_bundle_is_not_given_a_valid_fingerprint(self):
        from budian.conversion import adapter_fingerprint
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "adapter_config.json").write_text('{}')
            with self.assertRaisesRegex(ValueError, "weights/config missing"):
                adapter_fingerprint(root)
