import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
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
        self.assertNotIn("moe_backend", nvfp4["options"])
        self.assertTrue(any('nvfp4_per_token MoE requires the SM100' in issue
                            for issue in nvfp4['problems']))
        mxfp4 = resolve(self.config(quantization_override={"moe": "mxfp4"}),
                        {"gpus": [gpu(0, "12.1", 48000)]})
        self.assertEqual(mxfp4["options"]["moe_backend"], "b12x")
        ada = resolve(self.config(quantization_override={"moe": "nvfp4_per_token"}),
                      {"gpus": [gpu(0, "8.9", 48000)]})
        self.assertEqual(ada["options"], {})
        self.assertTrue(any('nvfp4_per_token MoE requires the SM100' in issue
                            for issue in ada['problems']))
        self.assertNotIn("moe_backend", ada)
        self.assertEqual(ada["kernel_dispatch"], "upstream_auto")

    def test_explicit_backend_is_never_overwritten(self):
        for capability in ("10.0", "12.0", "8.9"):
            plan = resolve(self.config(moe_backend="triton"),
                           {"gpus": [gpu(0, capability, 48000)]})
            self.assertEqual(plan["options"]["moe_backend"], "triton")
            self.assertEqual(plan["moe_backend"]["source"], "config")
            self.assertEqual(plan["kernel_dispatch"], "explicit_override_requires_validation")

    def test_explicit_b12x_rejects_online_per_token_nvfp4(self):
        config = self.config(moe_backend='b12x',
                             quantization_override={'moe': 'nvfp4_per_token'})
        plan = resolve(config, {'gpus': [gpu(0, '12.0', 48000)]})
        self.assertTrue(any('requires the SM100' in problem for problem in plan['problems']))
        self.assertTrue(any('does not support nvfp4_per_token' in problem for problem in plan['problems']))

    def test_sm100_per_token_preserves_upstream_dispatch(self):
        config = self.config(quantization_override={'moe': 'nvfp4_per_token'})
        plan = resolve(config, {'gpus': [gpu(0, '10.0', 180000)]})
        self.assertNotIn('moe_backend', plan['options'])
        self.assertFalse(any('nvfp4_per_token' in problem for problem in plan['problems']))

    def test_online_shorthands_reject_wrong_layer_kind(self):
        for override in ({'moe': 'nvfp4_weight_only'}, {'linear': 'nvfp4_per_token'},
                         {'moe': 'mxfp4_hadamard32'}, {'linear': 'lut_b_moe'}, {'moe': 'auto'}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.config(quantization_override=override).validate()
        self.config(quantization_override={'linear': 'nvfp4_weight_only',
                                           'moe': 'nvfp4_per_token'}).validate()

    def test_mixed_modelopt_requires_complete_expert_projection_coverage(self):
        from budian.optimization import _mixed_modelopt_expert_format
        profile = SimpleNamespace(num_hidden_layers=2, num_experts=2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = {f'model.layers.{layer}.mlp.{projection}': {'quant_algo': 'NVFP4'}
                       for layer in range(2) for projection in ('gate_proj', 'up_proj', 'down_proj')}
            recipe = {'quant_algo': 'MIXED_PRECISION', 'quantized_layers': entries}
            document = {'model_type': 'qwen4_moe', 'quantization_config':
                        {'quant_method': 'modelopt_mixed', 'quantization': recipe}}
            (root / 'config.json').write_text(json.dumps(document))
            self.assertEqual(_mixed_modelopt_expert_format(root, profile), 'NVFP4')
            del entries['model.layers.1.mlp.down_proj']
            (root / 'config.json').write_text(json.dumps(document))
            self.assertIsNone(_mixed_modelopt_expert_format(root, profile))
            entries['model.layers.1.mlp.down_proj'] = {'quant_algo': 'FP8'}
            (root / 'config.json').write_text(json.dumps(document))
            self.assertIsNone(_mixed_modelopt_expert_format(root, profile))
            document['quantization_config']['quantization'].pop('quantized_layers')
            entries['model.layers.1.mlp.down_proj'] = {'quant_algo': 'NVFP4'}
            (root / 'config.json').write_text(json.dumps(document))
            (root / 'hf_quant_config.json').write_text(json.dumps({
                'producer': {'name': 'modelopt'}, 'quantization':
                {'quant_algo': 'MIXED_PRECISION', 'quantized_layers': entries}}))
            self.assertEqual(_mixed_modelopt_expert_format(root, profile), 'NVFP4')

    def test_ple_dtype_precedence_and_mixed_layer_coverage(self):
        from types import SimpleNamespace
        from budian.optimization import _nvfp4_ple_declared
        profile = SimpleNamespace(ple_layers=(2, 5), ple_embedding_dtype=None)
        prefix = 'model.layers.{}.ple.ngram_embedding'
        layers = {prefix.format(2): {'quant_algo': 'NVFP4'}}
        recipe = {'quantized_layers': layers}
        self.assertFalse(_nvfp4_ple_declared(profile, recipe))
        layers[prefix.format(5) + '.weight'] = {'quant_algo': 'nvfp4'}
        self.assertTrue(_nvfp4_ple_declared(profile, recipe))
        profile.ple_embedding_dtype = 'float8_e4m3fn'
        self.assertFalse(_nvfp4_ple_declared(profile, recipe))
        profile.ple_embedding_dtype = None
        recipe['exclude_modules'] = ['*.ple.*']
        self.assertFalse(_nvfp4_ple_declared(profile, recipe))
        profile.ple_embedding_dtype = 'nvfp4'
        self.assertTrue(_nvfp4_ple_declared(profile, recipe))

    def test_oryn_preset_checks_checkpoint_while_custom_remains_unaffected(self):
        from budian.optimization import oryn_quantization_preset
        from test_qwen4_serve import qwen4_service_config
        from budian.runtime import model_profile
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model'
            config = qwen4_service_config(model)
            config.model_identity = 'oryn'
            profile = model_profile(config)
            self.assertFalse(oryn_quantization_preset(config, profile, [gpu(0, '12.0')])['supported'])
            document = json.loads((model / 'config.json').read_text())
            document['text_config']['ple_embedding_dtype'] = 'nvfp4'
            document['quantization_config'] = {'quant_method': 'modelopt',
                                                'quantization': {'quant_algo': 'NVFP4'}}
            (model / 'config.json').write_text(json.dumps(document))
            self.assertIn('NVFP4 PLE', oryn_quantization_preset(config, profile, [gpu(0, '12.0')])['reason'])
            profile = model_profile(config)
            self.assertTrue(oryn_quantization_preset(config, profile, [gpu(0, '12.0')])['supported'])
            self.assertFalse(oryn_quantization_preset(config, profile, [gpu(0, '8.9')])['supported'])
            mixed = oryn_quantization_preset(config, profile, [gpu(0, '10.0'), gpu(1, '12.0')])
            self.assertFalse(mixed['supported'])
            self.assertIn('mixed SM100 and SM12x dispatch', mixed['reason'])
            layers = {f'model.layers.{index}.mlp.{projection}': {'quant_algo': 'NVFP4'}
                      for index in range(profile.num_hidden_layers)
                      for projection in ('gate_proj', 'up_proj', 'down_proj')}
            document['quantization_config'] = {'quant_method': 'modelopt_mixed',
                                               'quantization': {'quant_algo': 'MIXED_PRECISION'}}
            (model / 'config.json').write_text(json.dumps(document))
            (model / 'hf_quant_config.json').write_text(json.dumps({
                'producer': {'name': 'modelopt'}, 'quantization':
                {'quant_algo': 'MIXED_PRECISION', 'quantized_layers': layers}}))
            from budian.model import native_loading
            metadata = native_loading(model)
            self.assertTrue(metadata['supported'])
            self.assertEqual(metadata['loader'], 'modelopt_mixed')
            # Embedded MIXED_PRECISION metadata lets vLLM pick the loader.
            self.assertFalse(metadata['explicit_loader_required'])
            plan = resolve(config, {'gpus': [gpu(0, '12.0', 48000)]})
            self.assertTrue(plan['oryn_quantization_preset']['supported'])
            self.assertEqual(plan['options']['moe_backend'], 'b12x')
            # A sidecar-only export needs an explicit upstream loader hint.
            document.pop('quantization_config')
            (model / 'config.json').write_text(json.dumps(document))
            metadata = native_loading(model)
            self.assertTrue(metadata['supported'])
            self.assertTrue(metadata['explicit_loader_required'])
            argv = command(config, {'native_loading': metadata}, execution=plan,
                           host={'enabled': False, 'engine_options': {}})
            self.assertEqual(argv[argv.index('--quantization') + 1], 'modelopt_mixed')
            config.model_identity = 'custom'
            # Identity controls the constitution, not default Qwen4 routing.
            self.assertTrue(oryn_quantization_preset(config, profile, [gpu(0, '12.0')])['supported'])
            config.kv_cache_dtype = 'fp8'  # Explicit custom precision opts out.
            self.assertIsNone(oryn_quantization_preset(config, profile, [gpu(0, '8.9')]))

    def test_blackwell_requires_float_four_bit_activations_and_valid_qsa_geometry(self):
        from test_qwen4_serve import qwen4_service_config
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model'
            config = qwen4_service_config(model)
            path = model / 'config.json'
            document = json.loads(path.read_text())
            document['text_config']['ple_embedding_dtype'] = 'nvfp4'
            hw = {'gpus': [gpu(0, '12.0', 48000)]}
            group = {'weights': {'type': 'float', 'num_bits': 4, 'group_size': 16,
                                 'strategy': 'tensor_group'}}
            document['quantization_config'] = {'quant_method': 'compressed-tensors',
                                                'config_groups': {'experts': group}}
            for bits, kind in [(8, 'float'), (4, 'int'), (4, 'float')]:
                group['input_activations'] = {'type': kind, 'num_bits': bits}
                path.write_text(json.dumps(document))
                plan = resolve(config, hw)
                self.assertEqual(plan['oryn_quantization_preset']['supported'], (bits, kind) == (4, 'float'))
            document['quantization_config'] = {'quant_method': 'modelopt',
                                               'quantization': {'quant_algo': 'NVFP4'},
                                               'config_groups': {'experts': {'input_activations': None}}}
            path.write_text(json.dumps(document))
            preset = resolve(config, hw)['oryn_quantization_preset']
            self.assertFalse(preset['supported'])
            self.assertEqual(preset['activation_bits'], 16)
            document['quantization_config'].pop('config_groups')
            document['text_config']['head_dim'] = 128
            path.write_text(json.dumps(document))
            self.assertTrue(any('head_dim=256' in p for p in resolve(config, hw)['problems']))

    def test_mixed_ple_controls_host_budget_even_with_a_known_repo_id(self):
        from test_qwen4_serve import qwen4_service_config
        from budian.runtime import model_profile
        from budian.hardware import host_ngram_requirement
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model'
            config = qwen4_service_config(model)
            config.repository.repo_id = 'Qwen/Qwen4-35B-A3B'
            path = model / 'config.json'
            document = json.loads(path.read_text())
            document['quantization_config'] = {'quant_method': 'modelopt_mixed', 'quantization': {
                'quant_algo': 'MIXED_PRECISION', 'quantized_layers': {
                    'model.layers.2.ple.ngram_embedding': {'quant_algo': 'NVFP4'}}}}
            path.write_text(json.dumps(document))
            self.assertEqual(host_ngram_requirement(model_profile(config), {})['host_ngram_bytes'],
                             11_520_000_000)
            document['text_config']['ple_embedding_dtype'] = 'float8_e4m3fn'
            path.write_text(json.dumps(document))
            self.assertEqual(model_profile(config).ple_embedding_dtype, 'float8_e4m3fn')

    def test_explicit_oryn_overrides_cannot_silently_defeat_nvfp4_preset(self):
        from test_qwen4_serve import qwen4_service_config
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model'
            config = qwen4_service_config(model)
            config.model_identity = 'oryn'
            document = json.loads((model / 'config.json').read_text())
            document['text_config']['ple_embedding_dtype'] = 'nvfp4'
            document['quantization_config'] = {'quant_method': 'modelopt',
                                                'quantization': {'quant_algo': 'NVFP4'}}
            (model / 'config.json').write_text(json.dumps(document))
            hardware = {'gpus': [gpu(0, '12.0', 48000)]}
            config.kv_cache_dtype = 'fp8'
            config.moe_backend = 'marlin'
            config.quantization_override = {'linear': 'fp8_per_block'}
            plan = resolve(config, hardware)
            self.assertTrue(any('requires NVFP4 KV' in item for item in plan['problems']))
            self.assertTrue(any('requires a native NVFP4 MoE backend' in item for item in plan['problems']))
            self.assertTrue(any('does not accept online quantization overrides' in item for item in plan['problems']))
            # Explicit custom configuration remains the operator's choice.
            config.model_identity = 'custom'
            custom = resolve(config, hardware)
            self.assertFalse(any('Oryn ' in item for item in custom['problems']))
            self.assertEqual(custom['options']['moe_backend'], 'marlin')

    def test_qwen4_nvfp4_default_dispatch_does_not_depend_on_constitution_identity(self):
        from test_qwen4_serve import qwen4_service_config
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model'
            config = qwen4_service_config(model)
            document = json.loads((model / 'config.json').read_text())
            document['text_config']['ple_embedding_dtype'] = 'nvfp4'
            document['quantization_config'] = {'quant_method': 'modelopt',
                                                'quantization': {'quant_algo': 'NVFP4'}}
            (model / 'config.json').write_text(json.dumps(document))
            for identity in ('oryn', 'custom'):
                config.model_identity = identity
                for capability, expected in (('10.0', 'cutlass'), ('12.0', 'b12x')):
                    with self.subTest(identity=identity, capability=capability):
                        plan = resolve(config, {'gpus': [gpu(0, capability, 48000)]})
                        self.assertEqual(plan['options']['moe_backend'], expected)
                        self.assertTrue(plan['oryn_quantization_preset']['supported'])
