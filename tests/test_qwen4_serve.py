"""Qwen4-35B-A3B serving defaults: config fields, argv, environment and CLI profile.

Fixtures are temporary ``config.json`` files; no vLLM process is started and no
weights are downloaded.
"""
import json
import asyncio
import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from budian.config import CONTEXT_LIMIT, NATIVE_CONTEXT_CEILING, Config, load
from budian.optimization import resolve, tuning_grid
from budian.runtime import command, engine_environment, model_profile, preflight, start

QWEN4_REPO = "Qwen/Qwen4-35B-A3B"

# Declared layer pattern of https://huggingface.co/Qwen/Qwen4-35B-A3B: every
# fourth layer is full attention (QSA), the rest are Gated DeltaNet layers.
LAYER_TYPES = [kind for _ in range(10)
               for kind in ("linear_attention", "linear_attention", "linear_attention", "full_attention")]

# Text fields declared by the checkpoint; only what the profile contract reads.
QWEN4_TEXT = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "max_position_embeddings": 1048576,
    "vocab_size": 248320,
    "layer_types": LAYER_TYPES,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "mtp_num_hidden_layers": 1,
    "mtp": {"hybrid": True, "num_hidden_layers": 1},
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    # PLE / Engram lookup table: 10,000,000 n-gram rows x 2,048 dims.
    "ple_layer_ids": [2],
    "ple_embed_dim": 2048,
    "ngram_vocab_size_base": 10_000_000,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
}


def qwen4_config(root, text_overrides=None):
    """Write a Qwen4 checkpoint ``config.json`` into ``root``; returns the path."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    text = json.loads(json.dumps(QWEN4_TEXT))
    text.update(text_overrides or {})
    document = {"architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": text,
                "vision_config": {"depth": 27, "hidden_size": 1152, "model_type": "qwen4_moe_vision"}}
    (root / "config.json").write_text(json.dumps(document))
    return str(root)


def qwen4_service_config(root, **fields):
    config = Config(**fields)
    config.repository.path = qwen4_config(root)
    return config


def value_after(argv, flag):
    return argv[argv.index(flag) + 1]


class Qwen4CommandTests(unittest.TestCase):
    def test_declared_recipe_defaults_are_mounted_for_the_qwen4_target(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model", auto_fit_context=True)
            config.attention_backend = "TRITON_ATTN"
            argv = command(config, {}, {"options": {"attention_backend": "TRITON_ATTN"},
                                        "selected_gpus": []})
            self.assertEqual(value_after(argv, "--kv-cache-dtype"), "nvfp4")
            self.assertIn("--trust-remote-code", argv)
            # The pinned CLI registers --enable-flashinfer-autotune; its
            # EnableDisableAction wrapper derives --disable-flashinfer-autotune
            # as the negative alias (static audit below).
            self.assertIn("--disable-flashinfer-autotune", argv)
            self.assertNotIn("--kernel-config.enable_flashinfer_autotune", argv)
            self.assertEqual(value_after(argv, "--attention-config.indexer_kv_dtype"), "fp8")
            self.assertIn("--language-model-only", argv)
            # Upstream auto-fit canonical form is -1 (ModelConfig.max_model_len
            # is an int with ge=-1). The CLI layer also accepts a human-readable
            # "auto" alias and maps it to -1 (arg_utils.py:406-408
            # human_readable_int_or_auto); Oryn passes the canonical -1.
            self.assertEqual(value_after(argv, "--max-model-len"), "-1")
            # QSA binds its own attention backend; the explicit flag must not leak.
            self.assertNotIn("--attention-backend", argv)
            # PLE/n-gram table is forced to host memory explicitly, never left
            # to the upstream EngramConfig default.
            self.assertEqual(json.loads(value_after(argv, "--engram-config")), {"cpu_offload": True})
            self.assertEqual(argv.count("--engram-config"), 1)
            # The recipe keeps prefix caching on; this is the existing default.
            self.assertIn("--enable-prefix-caching", argv)

    def test_pinned_vllm_derives_disable_flashinfer_autotune_alias(self):
        # Static audit of the pinned CLI. ``--disable-flashinfer-autotune`` is
        # not a literal add_argument either, but the server's
        # FlexibleArgumentParser registers BooleanOptionalAction as
        # EnableDisableAction, whose --enable- -> --disable- inverse makes the
        # flag a first-class negative alias. Oryn therefore keeps it.
        source_root = Path(os.environ.get('VLLM_NEW_SNAPSHOT')
                           or os.environ.get('ORYN_VLLM_SOURCE') or '')
        arg_utils = source_root / 'vllm/engine/arg_utils.py'
        parser_utils = source_root / 'vllm/utils/argparse_utils.py'
        entry = source_root / 'vllm/entrypoints/launchers/api_server/entry.py'
        if not arg_utils.is_file() or not parser_utils.is_file() or not entry.is_file():
            self.skipTest('pinned vLLM source snapshot is unavailable')
        tree = ast.parse(arg_utils.read_text())
        registered = {node.args[0].value for node in ast.walk(tree)
                      if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Attribute)
                      and node.func.attr == 'add_argument'
                      and node.args and isinstance(node.args[0], ast.Constant)
                      and isinstance(node.args[0].value, str)}
        self.assertIn('--enable-flashinfer-autotune', registered)
        self.assertIn('--kernel-config', registered)
        # The positive flag is registered with BooleanOptionalAction through
        # KernelConfig, and dotted sub-config keys are expanded before parsing.
        self.assertIn('kernel_kwargs["enable_flashinfer_autotune"]',
                      arg_utils.read_text())
        # The parser must turn that action into an enable/disable pair.
        parser_source = parser_utils.read_text()
        parser_tree = ast.parse(parser_source)
        action = next(node for node in parser_tree.body if isinstance(node, ast.ClassDef)
                      and node.name == 'EnableDisableAction')
        self.assertIn('BooleanOptionalAction', [ast.unparse(base) for base in action.bases])
        prefixes = next(ast.literal_eval(node.value) for node in action.body
                        if isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == '_inverse_prefixes'
                                for t in node.targets))
        self.assertEqual(prefixes['--enable-'], '--disable-')
        self.assertEqual(prefixes['--disable-'], '--enable-')
        self.assertIn('self.register("action", BooleanOptionalAction, EnableDisableAction)',
                      parser_source)
        self.assertIn('FlexibleArgumentParser(', entry.read_text())
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / 'model')
            argv = command(config, {}, {'options': {}, 'selected_gpus': []})
        self.assertIn('--disable-flashinfer-autotune', argv)
        self.assertNotIn('--kernel-config.enable_flashinfer_autotune', argv)

    def test_explicit_overrides_win_over_declared_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(
                Path(directory) / "model", max_model_len=8192, kv_cache_dtype="fp8",
                vision_enabled=True, trust_remote_code=False, disable_flashinfer_autotune=False,
                indexer_kv_dtype="bf16")
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(value_after(argv, "--kv-cache-dtype"), "fp8")
            self.assertEqual(value_after(argv, "--max-model-len"), "8192")
            self.assertEqual(value_after(argv, "--attention-config.indexer_kv_dtype"), "bf16")
            self.assertIn("--limit-mm-per-prompt", argv)
            for flag in ("--trust-remote-code", "--disable-flashinfer-autotune",
                         "--kernel-config.enable_flashinfer_autotune", "--language-model-only"):
                self.assertNotIn(flag, argv)
            # speculative-config belongs to speculation.plan; this layer must not duplicate it.
            self.assertNotIn("--speculative-config", argv)

    def test_declared_repository_id_mounts_defaults_before_weights_exist(self):
        config = Config(auto_fit_context=True)
        config.repository.repo_id = QWEN4_REPO
        argv = command(config, {}, {"options": {}, "selected_gpus": []})
        self.assertEqual(value_after(argv, "--kv-cache-dtype"), "nvfp4")
        self.assertIn("--trust-remote-code", argv)
        self.assertIn("--language-model-only", argv)

    def test_non_qwen4_models_never_receive_the_target_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            (model / "config.json").write_text(json.dumps({"model_type": "other_family"}))
            config = Config(auto_fit_context=True)
            config.repository.path = str(model)
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(value_after(argv, "--kv-cache-dtype"), "auto")
            self.assertNotIn("nvfp4", argv)
            self.assertEqual(value_after(argv, "--max-model-len"), "-1")
            self.assertEqual(argv.count("--max-model-len"), 1)
            for flag in ("--trust-remote-code", "--disable-flashinfer-autotune",
                         "--kernel-config.enable_flashinfer_autotune",
                         "--attention-config.indexer_kv_dtype", "--language-model-only"):
                self.assertNotIn(flag, argv)
            self.assertEqual(engine_environment(config), {})
            self.assertNotIn("--engram-config", argv)

    def test_declared_profile_without_engine_defaults_gets_no_qwen4_mounts(self):
        # A resolvable non-target checkpoint (declared geometry, no upstream
        # recipe) must not inherit Qwen4's flags either.
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            text = dict(QWEN4_TEXT, model_type="qwen3_5_text")
            (model / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text",
                                                          "text_config": text}))
            config = Config(auto_fit_context=True)
            config.repository.path = str(model)
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(value_after(argv, "--kv-cache-dtype"), "auto")
            self.assertEqual(value_after(argv, "--max-model-len"), "-1")
            for flag in ("--trust-remote-code", "--disable-flashinfer-autotune",
                         "--kernel-config.enable_flashinfer_autotune",
                         "--attention-config.indexer_kv_dtype", "--language-model-only"):
                self.assertNotIn(flag, argv)
            self.assertEqual(engine_environment(config), {})
            self.assertNotIn("--engram-config", argv)

    def test_auto_fit_context_mounts_minus_one_and_skips_attention_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model", auto_fit_context=True)
            config.attention_backend = "FLASHINFER"
            argv = command(config, {}, {"options": {"attention_backend": "FLASHINFER"},
                                        "selected_gpus": []})
            self.assertEqual(value_after(argv, "--max-model-len"), "-1")
            self.assertNotIn("--attention-backend", argv)
            # A fixed length still wins when automatic fitting is disabled.
            fixed = qwen4_service_config(Path(directory) / "model2", auto_fit_context=False,
                                         max_model_len=32768)
            fixed_argv = command(fixed, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(value_after(fixed_argv, "--max-model-len"), "32768")

    def test_declared_nvfp4_kv_is_auto_selected_on_blackwell(self):
        from test_optimization import gpu
        from budian.optimization import effective_kv_dtype
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model", auto_fit_context=True)
            profile = model_profile(config)
            # Blackwell SM10x and SM12x use NVFP4 by default.
            for capability in ("10.0", "10.1", "10.3", "12.0", "12.1"):
                with self.subTest(capability=capability):
                    argv = command(config, {}, {"options": {},
                                                "selected_gpus": [gpu(0, capability)]})
                    self.assertEqual(value_after(argv, "--kv-cache-dtype"), "nvfp4")
                    dtype, policy = effective_kv_dtype(config, profile, [gpu(0, capability)])
                    self.assertEqual(dtype, "nvfp4")
                    self.assertTrue(policy["engine_supported"])
                    self.assertTrue(policy["oryn_default_selected"])
            from budian.hardware import kv_dtype_accounting
            self.assertEqual(kv_dtype_accounting(profile, config, ["12.0"])["kv_cache_dtype"], "nvfp4")
            dtype, policy = effective_kv_dtype(config, profile, [gpu(0, "8.9")])
            self.assertIsNone(dtype)
            self.assertEqual(policy["requested"], "int4")
            self.assertFalse(policy["engine_supported"])
            self.assertIsNone(kv_dtype_accounting(profile, config, ["8.9"])["element_bytes"])
            ada = resolve(config, {"gpus": [gpu(0, "8.9")]})
            self.assertTrue(any("INT4 KV" in problem for problem in ada["problems"]))
            self.assertNotIn("--kv-cache-dtype", command(config, {}, ada))
            for capability, reason, engine_supported in (
                    ("9.0", "nvfp4_kv_engine_supported_not_oryn_default_outside_sm100", True),):
                with self.subTest(capability=capability):
                    argv = command(config, {}, {"options": {},
                                                "selected_gpus": [gpu(0, capability)]})
                    self.assertEqual(value_after(argv, "--kv-cache-dtype"), "fp8")
                    dtype, policy = effective_kv_dtype(config, profile, [gpu(0, capability)])
                    self.assertEqual(dtype, "fp8")
                    self.assertEqual(policy["requested"], "nvfp4")
                    self.assertEqual(policy["reason"], reason)
                    self.assertEqual(policy["engine_supported"], engine_supported)
                    self.assertFalse(policy["oryn_default_selected"])
                    self.assertEqual(policy["verification"], "pending_verification")
            # An explicit NVFP4 request is never silently replaced; it is kept
            # and flagged (the engine may emulate or reject it).
            explicit = qwen4_service_config(Path(directory) / "model2", kv_cache_dtype="nvfp4")
            explicit_profile = model_profile(explicit)
            argv = command(explicit, {}, {"options": {}, "selected_gpus": [gpu(0, "12.0")]})
            self.assertEqual(value_after(argv, "--kv-cache-dtype"), "nvfp4")
            dtype, policy = effective_kv_dtype(explicit, explicit_profile, [gpu(0, "12.0")])
            self.assertEqual(dtype, "nvfp4")
            self.assertEqual(policy["source"], "config")
            self.assertEqual(policy["verification"], "pending_verification")
            # The policy distinguishes engine support from our default choice.
            self.assertTrue(policy["engine_supported"])
            # Undetected hardware keeps the declared default; it stays pending.
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(value_after(argv, "--kv-cache-dtype"), "nvfp4")
            dtype, policy = effective_kv_dtype(config, profile, [])
            self.assertEqual(dtype, "nvfp4")
            self.assertEqual(policy["hardware"], "not_detected")
            self.assertEqual(policy["verification"], "pending_verification")

    def test_qwen4_qsa_rejects_fp8_e5m2_before_launch(self):
        # QSA's KV whitelist stops at fp8_e4m3, so a Qwen4 target must not start
        # with fp8_e5m2. The argv also never mounts the rejected token; legacy
        # non-Qwen4 checkpoints keep their explicit value.
        from test_core import fixture
        from test_optimization import gpu
        from budian.runtime import qwen4_precision_problems, target_kv_dtype
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            config = Config(kv_cache_dtype="fp8_e5m2",
                            evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(model)
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(value_after(argv, "--kv-cache-dtype"), "fp8")
            dtype, policy = target_kv_dtype(config, model_profile(config), [])
            self.assertEqual(dtype, "fp8")
            self.assertEqual(policy["requested"], "fp8_e5m2")
            self.assertEqual(policy["reason"], "qwen4_qsa_rejects_fp8_e5m2")
            self.assertFalse(policy["engine_supported"])
            hardware = {"gpus": [gpu(0, "10.0", 48000)],
                        "packages": {"vllm": "fixture", "torch": "fixture"},
                        "cuda_runtime": {"available": True},
                        "cuda_visible_devices": None}
            with patch("budian.runtime.detect", return_value=hardware), \
                 patch("budian.runtime.host_kv_plan",
                       return_value={"enabled": False, "engine_options": {}}):
                result = preflight(config)
            self.assertFalse(result["ready"])
            self.assertTrue(any("Qwen4 QSA does not accept fp8_e5m2" in problem
                                for problem in result["problems"]))
            self.assertTrue(any("fp8_e5m2" in problem for problem in qwen4_precision_problems(
                config, model_profile(config), {"selected_gpus": [gpu(0, "10.0")]})))
            legacy = Config(kv_cache_dtype="fp8_e5m2")
            legacy.repository.path = str(Path(directory) / "other")
            legacy_argv = command(legacy, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(value_after(legacy_argv, "--kv-cache-dtype"), "fp8_e5m2")

    def test_explicit_engram_config_wins_over_the_host_offload_default(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model")
            config.engram_config = {"cpu_offload": False, "embedding_across_dp": True}
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(json.loads(value_after(argv, "--engram-config")),
                             {"cpu_offload": False, "embedding_across_dp": True})
            self.assertEqual(argv.count("--engram-config"), 1)

    def test_explicit_engram_config_is_skipped_without_declared_ngram_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            (model / "config.json").write_text(json.dumps({"model_type": "other_family"}))
            config = Config(auto_fit_context=True, engram_config={"cpu_offload": True})
            config.repository.path = str(model)
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertNotIn("--engram-config", argv)

    def test_model_profile_resolution_order(self):
        with tempfile.TemporaryDirectory() as directory:
            model = qwen4_config(Path(directory) / "model")
            local = Config()
            local.repository.path = model
            self.assertEqual(model_profile(local).name, "Qwen4-35B-A3B")
            remote = Config()
            remote.repository.repo_id = QWEN4_REPO
            self.assertEqual(model_profile(remote).repo_id, QWEN4_REPO)
            unknown = Config()
            self.assertIsNone(model_profile(unknown))


class Qwen4EnvironmentTests(unittest.TestCase):
    def test_direct_worker_rejects_conflicting_hardware_preset_before_backend_spawn(self):
        from budian.worker import _run
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = qwen4_service_config(root / 'model', state_dir=str(root / 'state'))
            hardware = {'gpus': [gpu(0, '12.0', 48000)], 'cuda_visible_devices': None}
            with patch('budian.worker.detect', return_value=hardware), \
                 patch('budian.worker.resource.setrlimit'), \
                 patch('budian.worker.subprocess.Popen') as popen:
                with self.assertRaisesRegex(ValueError, 'NVFP4 preset requires'):
                    asyncio.run(_run(config, root / 'config.json'))
            popen.assert_not_called()

    def test_direct_worker_enforces_oryn_attention_precision(self):
        from budian.worker import _run
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            config = qwen4_service_config(model, model_identity='oryn', state_dir=str(root / 'state'))
            document = json.loads((model / 'config.json').read_text())
            document['text_config']['ple_embedding_dtype'] = 'nvfp4'
            document['quantization_config'] = {
                'quant_method': 'modelopt', 'quantization': {'quant_algo': 'NVFP4'}}
            (model / 'config.json').write_text(json.dumps(document))
            hardware = {'gpus': [gpu(0, '12.0', 48000)], 'cuda_visible_devices': None}
            with patch('budian.worker.detect', return_value=hardware), \
                 patch('budian.worker.resource.setrlimit'), \
                 patch('budian.worker.subprocess.Popen') as popen:
                with self.assertRaisesRegex(ValueError, 'decodes NVFP4 KV to FP16'):
                    asyncio.run(_run(config, root / 'config.json'))
            popen.assert_not_called()

    def test_oryn_requests_upstream_strict_quantization_without_a16_override(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / 'model', model_identity='oryn')
            with patch.dict(os.environ, {'VLLM_STRICT_QUANT_SCHEME': '0',
                                         'VLLM_B12X_MOE_FP4_FORCE_A16': '1'}):
                environment = engine_environment(config)
            self.assertEqual(environment['VLLM_STRICT_QUANT_SCHEME'], '1')
            self.assertEqual(environment['VLLM_B12X_MOE_FP4_FORCE_A16'], '0')
            config.moe_backend = 'marlin'
            self.assertEqual(engine_environment(config)['VLLM_STRICT_QUANT_SCHEME'], '1')
            config.model_identity = 'custom'
            self.assertNotIn('VLLM_STRICT_QUANT_SCHEME', engine_environment(config))

    def test_qwen4_nvfp4_weights_request_strict_dispatch_even_with_custom_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model'
            config = qwen4_service_config(model)
            document = json.loads((model / 'config.json').read_text())
            document['quantization_config'] = {
                'quant_method': 'modelopt', 'quantization': {'quant_algo': 'NVFP4'}}
            (model / 'config.json').write_text(json.dumps(document))
            environment = engine_environment(config)
            self.assertEqual(config.model_identity, 'custom')
            self.assertEqual(environment['VLLM_STRICT_QUANT_SCHEME'], '1')
            self.assertEqual(environment['VLLM_B12X_MOE_FP4_FORCE_A16'], '0')
            config.moe_backend = 'marlin'
            self.assertNotIn('VLLM_STRICT_QUANT_SCHEME', engine_environment(config))

    def test_engine_environment_is_declared_and_never_applied_to_the_caller(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model")
            self.assertEqual(engine_environment(config), {"VLLM_USE_RUST_FRONTEND": "1"})
            self.assertNotIn("VLLM_USE_RUST_FRONTEND", os.environ)
            self.assertEqual(Config().validate().vllm_rust_frontend, None)
            explicit = qwen4_service_config(Path(directory) / "model2", vllm_rust_frontend=False)
            self.assertEqual(engine_environment(explicit), {"VLLM_USE_RUST_FRONTEND": "0"})
            unrelated = Config()
            self.assertEqual(engine_environment(unrelated), {})

    def test_start_passes_the_declared_environment_to_the_supervisor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(state_dir=str(root / "state"))
            config.repository.path = qwen4_config(root / "model")
            config.validate()
            child = MagicMock()
            child.pid = 424242
            child.poll.return_value = None
            child.wait.return_value = 0
            with patch("budian.runtime.preflight", return_value={"ready": True}), \
                 patch("budian.runtime.subprocess.Popen", return_value=child) as popen, \
                 patch.dict(os.environ, {"BUDIAN_API_KEY": "fixture-key"}):
                start(config, root / "config.json")
            child_environment = popen.call_args.kwargs["env"]
            self.assertEqual(child_environment["VLLM_USE_RUST_FRONTEND"], "1")
            # The parent environment still supplies the rest explicitly.
            self.assertEqual(child_environment["BUDIAN_API_KEY"], "fixture-key")
            self.assertNotIn("VLLM_USE_RUST_FRONTEND", os.environ)

    def test_background_start_overrides_inherited_quantization_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = qwen4_service_config(root / 'model', model_identity='oryn',
                                          state_dir=str(root / 'state'))
            child = MagicMock(pid=424242)
            child.poll.return_value = None
            with patch('budian.runtime.preflight', return_value={'ready': True}), \
                 patch('budian.runtime.subprocess.Popen', return_value=child) as popen, \
                 patch.dict(os.environ, {'BUDIAN_API_KEY': 'fixture-key',
                                         'VLLM_STRICT_QUANT_SCHEME': '0',
                                         'VLLM_B12X_MOE_FP4_FORCE_A16': '1'}):
                start(config, root / 'config.json')
            env = popen.call_args.kwargs['env']
            self.assertEqual(env['VLLM_STRICT_QUANT_SCHEME'], '1')
            self.assertEqual(env['VLLM_B12X_MOE_FP4_FORCE_A16'], '0')


class Qwen4ConfigValidationTests(unittest.TestCase):
    def test_nvfp4_kv_is_accepted_and_unknown_formats_are_rejected(self):
        self.assertEqual(Config(kv_cache_dtype="nvfp4").validate().kv_cache_dtype, "nvfp4")
        for value in ("mxfp8", "nvfp4 ", "fp4", "auto "):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(kv_cache_dtype=value).validate()

    def test_new_engine_fields_validate_and_allow_null(self):
        overridden = Config(kv_cache_dtype="nvfp4", indexer_kv_dtype="fp8", mtp_draft_tokens=3,
                            mtp_index_share=True, trust_remote_code=True,
                            disable_flashinfer_autotune=True, vllm_rust_frontend=True).validate()
        self.assertEqual(overridden.mtp_draft_tokens, 3)
        self.assertTrue(overridden.mtp_index_share)
        Config(indexer_kv_dtype=None, mtp_draft_tokens=None, mtp_index_share=None,
               trust_remote_code=None, disable_flashinfer_autotune=None,
               vllm_rust_frontend=None).validate()
        for kwargs in ({"indexer_kv_dtype": "fp8!"}, {"indexer_kv_dtype": 8},
                       {"mtp_draft_tokens": 0}, {"mtp_draft_tokens": 9},
                       {"mtp_draft_tokens": 3.5}, {"mtp_index_share": "yes"},
                       {"trust_remote_code": 1}, {"disable_flashinfer_autotune": "on"},
                       {"vllm_rust_frontend": []}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()

    def test_legacy_config_without_the_new_fields_still_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(json.dumps({"kv_cache_dtype": "fp8", "mtp_draft_tokens": 2,
                                        "repository": {"repo_id": "old/model"}}))
            loaded = load(path)
            self.assertEqual(loaded.kv_cache_dtype, "fp8")
            self.assertEqual(loaded.mtp_draft_tokens, 2)
            for name in ("indexer_kv_dtype", "mtp_index_share", "trust_remote_code",
                         "disable_flashinfer_autotune", "vllm_rust_frontend"):
                self.assertIsNone(getattr(loaded, name))


class Qwen4OptimizationTests(unittest.TestCase):
    def test_declared_moe_target_enters_the_execution_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model", kv_cache_dtype="bfloat16")
            plan = resolve(config, {"gpus": []})
            self.assertEqual(plan["model_type"], "qwen4_moe")
            self.assertTrue(plan["hybrid_attention"])
            self.assertEqual(plan["kv_geometry"]["declared"], "bfloat16")
            # 2 * 10 full-attention layers * 2 KV heads * 256 head_dim * 2 bytes
            self.assertEqual(plan["kv_geometry"]["bytes_per_token_per_sequence"], 20_480)
            declared = resolve(config, {"gpus": []})
            self.assertEqual(declared["signature"], plan["signature"])

    def test_declared_nvfp4_kv_is_not_fabricated_as_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model")
            config.attention_backend = "TRITON_ATTN"
            plan = resolve(config, {"gpus": []})
            self.assertEqual(plan["kv_geometry"]["declared"], "nvfp4")
            self.assertEqual(plan["kv_geometry"]["source"], "model_profile")
            self.assertIsNone(plan["kv_geometry"]["element_bytes"])
            self.assertIn("1/3.6", plan["kv_geometry"]["note"])
            self.assertNotIn("attention_backend", plan["options"])
            self.assertEqual(plan["attention_backend_ignored"]["reason"],
                             "qwen4_qsa_binds_attention_backend")

    def test_moe_search_points_are_labelled_and_never_claimed_as_winners(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model")
            grid = tuning_grid(config, {"gpus": []})
            candidates = {case["id"]: case for case in grid["candidates"]}
            for size in (4096, 8192, 16384):
                case = candidates[f"moe-search-batch-{size}"]
                self.assertTrue(case["search_point"])
                self.assertTrue(case["settings"]["chunked_prefill"])
                self.assertEqual(case["settings"]["max_num_batched_tokens"], size)
            self.assertEqual(grid["status"], "requires_real_runs")
            # Candidates must remain valid configurations.
            from dataclasses import replace
            for case in grid["candidates"]:
                replace(config, **case["settings"]).validate()


class Qwen4HostNgramTests(unittest.TestCase):
    def test_pinned_vllm_ple_disk_offload_takes_precedence_over_cpu(self):
        import ast
        source = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/root/workspace/vllm-diff/new')) / (
            'vllm/models/qwen4_exp/nvidia/ngram_embedding.py')
        if not source.is_file():
            self.skipTest('pinned vLLM source snapshot is unavailable')
        tree = ast.parse(source.read_text())
        assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.AnnAssign)
                          and isinstance(node.target, ast.Name) and node.target.id == 'embedding_cls')
        # With no peer group, the next conditional checks disk first. Its
        # branch returns the disk class before the later cpu_offload branch.
        disk = assignment.value.orelse
        self.assertEqual(ast.unparse(disk.test), 'engram_config is not None and engram_config.disk_offload')
        self.assertEqual(disk.body.id, 'Qwen4ExpPLEDiskOffloadEmbedding')
        cpu = disk.orelse.orelse
        self.assertEqual(ast.unparse(cpu.test), 'engram_config is not None and engram_config.cpu_offload')
        self.assertEqual(cpu.body.id, 'Qwen4ExpPLEPinnedHostEmbedding')

    def profile(self, directory, text_overrides=None):
        config = qwen4_service_config(Path(directory) / "model")
        if text_overrides:
            config.repository.path = qwen4_config(Path(directory) / "typed", text_overrides)
        return model_profile(config)

    def test_declared_table_dtype_drives_the_host_requirement(self):
        from budian.hardware import host_ngram_requirement
        with tempfile.TemporaryDirectory() as directory:
            host = {"host_memory": {"total_bytes": 86 << 30, "available_bytes": 70 << 30}}
            bf16 = host_ngram_requirement(self.profile(directory), host)
            self.assertEqual(bf16["elements"], 20_480_000_000)
            self.assertEqual(bf16["embedding_dtype"], "bfloat16")
            self.assertEqual(bf16["host_ngram_bytes"], 40_960_000_000)
            self.assertFalse(bf16["below_requirement"])
            fp8 = host_ngram_requirement(
                self.profile(directory, {"ple_embedding_dtype": "float8_e4m3fn"}), host)
            self.assertEqual(fp8["embedding_dtype"], "float8_e4m3fn")
            self.assertEqual(fp8["element_bytes"], 1.0)
            self.assertEqual(fp8["host_ngram_bytes"], 20_480_000_000)
            nvfp4 = host_ngram_requirement(
                self.profile(directory, {"ple_embedding_dtype": "nvfp4"}), host)
            self.assertEqual(nvfp4["embedding_dtype"], "nvfp4")
            self.assertEqual(nvfp4["host_ngram_bytes"], 11_520_000_000)
            self.assertEqual(nvfp4["source"], "declared ple_embedding_dtype")

    def test_requirement_warns_only_on_an_actual_shortfall(self):
        from budian.hardware import host_ngram_requirement
        with tempfile.TemporaryDirectory() as directory:
            profile = self.profile(directory)
            # 80 GB+ AutoDL host: the 41 GB BF16 table is viable, no near-limit alarm.
            roomy = host_ngram_requirement(
                profile, {"host_memory": {"total_bytes": 86 << 30, "available_bytes": 70 << 30}})
            self.assertFalse(roomy["below_requirement"])
            short = host_ngram_requirement(
                profile, {"host_memory": {"total_bytes": 86 << 30, "available_bytes": 8 << 30}})
            self.assertTrue(short["below_requirement"])
            self.assertGreater(short["required_bytes"], short["available_bytes"])
            # Undetected host memory stays unknown instead of guessing a warning.
            self.assertIsNone(host_ngram_requirement(profile, {})["below_requirement"])

    def test_legacy_profiles_without_declared_table_keep_previous_behaviour(self):
        from budian.hardware import host_ngram_requirement
        self.assertIsNone(host_ngram_requirement(None, {"host_memory": {}}))
        plain = Config()
        self.assertIsNone(host_ngram_requirement(model_profile(plain), {"host_memory": {}}))


class Qwen4PreflightBindingTests(unittest.TestCase):
    def test_unbound_session_enforcement_is_rejected_before_launch(self):
        from test_core import fixture
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            config = Config(cpu_kv_cache_gib=8, session_kv_mode='enforce',
                            evidence_path=str(root / 'missing.json'))
            config.repository.path = str(model)
            hardware = {'gpus': [gpu(0, '8.9', 48000)], 'packages': {'vllm': 'fixture', 'torch': 'fixture'},
                        'cuda_runtime': {'available': True}, 'cuda_visible_devices': None}
            with patch('budian.runtime.detect', return_value=hardware), \
                 patch('budian.runtime.host_kv_plan', return_value={'enabled': False, 'engine_options': {}}):
                result = preflight(config)
            self.assertTrue(any('session KV enforcement is unavailable' in problem for problem in result['problems']))
            self.assertFalse(result['ready'])

    def test_qwen4_cpu_kv_offload_warns_when_explicitly_enabled(self):
        from test_core import fixture
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            config = Config(cpu_kv_cache_gib=8, evidence_path=str(root / 'missing.json'))
            config.repository.path = str(model)
            hardware = {'gpus': [gpu(0, '8.9', 48000)], 'packages': {'vllm': 'fixture', 'torch': 'fixture'},
                        'cuda_runtime': {'available': True}, 'cuda_visible_devices': None}
            with patch('budian.runtime.detect', return_value=hardware), \
                 patch('budian.runtime.host_kv_plan', return_value={'enabled': False, 'engine_options': {}}):
                for mode in ('off', 'observe', 'enforce'):
                    with self.subTest(mode=mode):
                        config.session_kv_mode = mode
                        result = preflight(config)
                        self.assertTrue(any('Qwen4 QSA CPU KV connector compatibility is unverified' in p
                                            for p in result['warnings']))
                        if mode == 'enforce':
                            self.assertFalse(result['ready'])
                config.cpu_kv_cache_gib = 0
                config.session_kv_mode = 'off'
                result = preflight(config)
                self.assertFalse(any('Qwen4 QSA CPU KV connector compatibility is unverified' in p
                                     for p in result['warnings']))

    def test_packed_ple_manifest_requires_the_preparation_step(self):
        from test_core import fixture
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            document = json.loads((model / 'config.json').read_text())
            document['quantization_config'] = {
                'quant_method': 'compressed-tensors', 'format': 'nvfp4-pack-quantized',
                'config_groups': {'group_0': {'weights': {
                    'num_bits': 4, 'type': 'float', 'strategy': 'tensor_group',
                    'group_size': 16}, 'input_activations': {
                    'num_bits': 4, 'type': 'float', 'strategy': 'tensor_group',
                    'group_size': 16}}}}
            (model / 'config.json').write_text(json.dumps(document))
            (model / 'ple_manifest.json').write_text(json.dumps({
                'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0': {
                    'rows': 10, 'cols': 128, 'group_size': 16,
                    'layout': 'weight_packed + weight_scale (e4m3) + weight_global_scale',
                    'dequant': 'fixture'}}))
            config = Config(evidence_path=str(root / 'missing.json'))
            config.repository.path = str(model)
            hardware = {'gpus': [gpu(0, '10.0', 48000)],
                        'packages': {'vllm': 'fixture', 'torch': 'fixture'},
                        'cuda_runtime': {'available': True}, 'cuda_visible_devices': None}
            with patch('budian.runtime.detect', return_value=hardware), \
                 patch('budian.runtime.host_kv_plan',
                       return_value={'enabled': False, 'engine_options': {}}):
                result = preflight(config)
            self.assertTrue(any('ple_embedding_dtype' in problem
                                for problem in result['problems']))

    def test_ada_int4_preset_without_a_usable_kv_layout_blocks_preflight(self):
        # SM89's Qwen4 preset asks for INT4 KV, which the pinned QSA backend
        # does not implement. Strict startup must stop with a clear reason and
        # without mounting a KV dtype flag.
        from test_core import fixture
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            config = Config(evidence_path=str(root / 'missing.json'))
            config.repository.path = str(model)
            hardware = {'gpus': [gpu(0, '8.9', 48000)],
                        'packages': {'vllm': 'fixture', 'torch': 'fixture'},
                        'cuda_runtime': {'available': True}, 'cuda_visible_devices': None}
            with patch('budian.runtime.detect', return_value=hardware), \
                 patch('budian.runtime.host_kv_plan',
                       return_value={'enabled': False, 'engine_options': {}}):
                result = preflight(config)
            self.assertFalse(result['ready'])
            self.assertTrue(any('Ada INT4 preset requires Qwen4 QSA INT4 KV support'
                                in problem for problem in result['problems']))
            self.assertNotIn('--kv-cache-dtype', result['command'])
            self.assertIsNone(result['expected_environment']['kv_cache_dtype'])
            self.assertIsNone(
                result['expected_environment']['kv_cache_dtype_policy']['selected'])

    def test_explicit_nvfp4_kv_on_rejected_qsa_geometry_blocks_preflight(self):
        # NVFP4 KV is not a generic switch: the pinned QSA gate requires
        # head_dim=256. An explicit request must fail before weight loading.
        from test_core import fixture
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            document = json.loads((model / 'config.json').read_text())
            document['text_config']['head_dim'] = 128
            (model / 'config.json').write_text(json.dumps(document))
            config = Config(kv_cache_dtype='nvfp4',
                            evidence_path=str(root / 'missing.json'))
            config.repository.path = str(model)
            hardware = {'gpus': [gpu(0, '10.0', 48000)],
                        'packages': {'vllm': 'fixture', 'torch': 'fixture'},
                        'cuda_runtime': {'available': True}, 'cuda_visible_devices': None}
            with patch('budian.runtime.detect', return_value=hardware), \
                 patch('budian.runtime.host_kv_plan',
                       return_value={'enabled': False, 'engine_options': {}}):
                result = preflight(config)
            self.assertFalse(result['ready'])
            self.assertTrue(any('only engine-supported by Qwen4 QSA with head_dim=256'
                                in problem for problem in result['problems']))
            self.assertEqual(result['expected_environment']['kv_cache_dtype'], 'nvfp4')

    def test_explicit_nvfp4_kv_on_ada_reports_a_kept_request_not_a_fake_fallback(self):
        # SM89 passes the QSA gate for storage but is outside Oryn's SM100
        # default; the warning must say the request is kept and pending.
        from test_core import fixture
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            config = Config(kv_cache_dtype='nvfp4',
                            evidence_path=str(root / 'missing.json'))
            config.repository.path = str(model)
            hardware = {'gpus': [gpu(0, '8.9', 48000)],
                        'packages': {'vllm': 'fixture', 'torch': 'fixture'},
                        'cuda_runtime': {'available': True}, 'cuda_visible_devices': None}
            with patch('budian.runtime.detect', return_value=hardware), \
                 patch('budian.runtime.host_kv_plan',
                       return_value={'enabled': False, 'engine_options': {}}):
                result = preflight(config)
            self.assertEqual(result['expected_environment']['kv_cache_dtype'], 'nvfp4')
            self.assertTrue(any('remains the explicit request' in warning
                                for warning in result['warnings']))
            self.assertFalse(any('fell back from nvfp4 to nvfp4' in warning
                                 for warning in result['warnings']))

    def test_service_plan_reports_the_qwen4_kv_dtype_rejections(self):
        # `oryn service-plan` is a startup-facing summary: it must not present
        # a dtype the runtime preflight rejects as usable. Hardware-dependent
        # gates remain in runtime.preflight; family/geometry facts are shared.
        from test_core import fixture
        from budian.service_profile import profile as service_profile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            with patch('budian.service_profile._vllm_engine_root', return_value=None):
                rejected = Config(kv_cache_dtype='fp8_e5m2')
                rejected.repository.path = str(model)
                summary = service_profile(rejected)
            self.assertIn('qwen4_qsa_rejects_fp8_e5m2_use_fp8_fp8_e4m3_bfloat16_or_nvfp4',
                          summary['warnings'])
            self.assertEqual(summary['kv_dtype'], 'fp8_e5m2')
            self.assertEqual(summary['kv_dtype_policy']['selected'], 'fp8')
            self.assertEqual(summary['kv_dtype_policy']['reason'],
                             'qwen4_qsa_rejects_fp8_e5m2')
            # The geometry reflects the effective argv dtype, but names the
            # original request and the reason so it is never a silent rewrite.
            self.assertEqual(summary['kv_geometry']['kv_cache_dtype'], 'fp8')
            self.assertEqual(summary['kv_geometry']['requested_kv_cache_dtype'], 'fp8_e5m2')
            self.assertEqual(summary['kv_geometry']['dtype_fallback_reason'],
                             'qwen4_qsa_rejects_fp8_e5m2')

            document = json.loads((model / 'config.json').read_text())
            document['text_config']['head_dim'] = 128
            (model / 'config.json').write_text(json.dumps(document))
            with patch('budian.service_profile._vllm_engine_root', return_value=None):
                geometry = Config(kv_cache_dtype='nvfp4')
                geometry.repository.path = str(model)
                summary = service_profile(geometry)
            self.assertIn('qwen4_qsa_nvfp4_kv_requires_head_dim_256_declared_128',
                          summary['warnings'])
            self.assertEqual(summary['kv_dtype_policy']['requested'], 'nvfp4')
            self.assertEqual(summary['kv_geometry']['requested_kv_cache_dtype'], 'nvfp4')

            # Legacy non-Qwen4 checkpoints keep fp8_e5m2 loadable and are not
            # labelled with a Qwen4 rejection.
            legacy_model = root / 'legacy'
            legacy_model.mkdir()
            (legacy_model / 'config.json').write_text(
                json.dumps({'model_type': 'other_family'}))
            with patch('budian.service_profile._vllm_engine_root', return_value=None):
                legacy = Config(kv_cache_dtype='fp8_e5m2')
                legacy.repository.path = str(legacy_model)
                summary = service_profile(legacy)
            self.assertIsNone(summary['kv_dtype_policy'])
            self.assertFalse(any('qwen4_qsa' in warning for warning in summary['warnings']))
            self.assertEqual(summary['kv_geometry'], None)

    def test_pinned_qsa_source_declares_connector_unsupported(self):
        import ast
        source = Path(os.environ.get('VLLM_NEW_SNAPSHOT', '/root/workspace/vllm-diff/new')) / (
            'vllm/models/qwen4_exp/nvidia/qsa.py')
        if not source.is_file():
            self.skipTest('pinned vLLM source snapshot is unavailable')
        tree = ast.parse(source.read_text())
        backend = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                       and node.name == 'Qwen4ExpQSABackend')
        method = next(node for node in backend.body if isinstance(node, ast.FunctionDef)
                      and node.name == 'supports_kv_connector')
        self.assertEqual(len(method.body), 1)
        self.assertIsInstance(method.body[0], ast.Return)
        self.assertIs(method.body[0].value.value, False)

    def test_sm12_engine_probe_requires_qsa_dispatch_and_kernel(self):
        from budian.runtime import installed_qsa_sm12_nvfp4_support
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / 'models/qwen4_exp/nvidia'
            (base / 'ops').mkdir(parents=True)
            (base / 'qsa.py').write_text('has_device_capability(110)\nqsa_nvfp4_triton()\n')
            self.assertFalse(installed_qsa_sm12_nvfp4_support(directory))
            (base / 'ops/qsa_nvfp4_triton.py').write_text('# kernel\n')
            self.assertTrue(installed_qsa_sm12_nvfp4_support(directory))
            (base / 'qsa.py').write_text('# old engine\n')
            self.assertFalse(installed_qsa_sm12_nvfp4_support(directory))
    def test_effective_nvfp4_kv_is_bound_into_evidence_and_verification_checks(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            config = Config(auto_fit_context=True,
                            evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(model)
            hardware = {"gpus": [], "packages": {"vllm": "fixture", "torch": None},
                        "cuda_runtime": {"available": False}, "cuda_visible_devices": None}
            with patch("budian.runtime.detect", return_value=hardware):
                result = preflight(config)
            self.assertEqual(result["expected_environment"]["kv_cache_dtype"], "nvfp4")
            self.assertIn("verification missing: kv_scale_quality", result["warnings"])
            self.assertIn("--kv-cache-dtype", result["command"])
            expected = result["expected_environment"]
            self.assertEqual(expected["engram_config"], {"cpu_offload": True})
            requirement = expected["host_ngram_requirement"]
            self.assertEqual(requirement["elements"], 20_480_000_000)
            self.assertEqual(requirement["embedding_dtype"], "bfloat16")
            self.assertEqual(requirement["host_ngram_bytes"], 40_960_000_000)
            command_argv = result["command"]
            self.assertEqual(json.loads(command_argv[command_argv.index("--engram-config") + 1]),
                             {"cpu_offload": True})


    def test_preflight_requires_sm12_nvfp4_engine_support(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            config = Config(auto_fit_context=True,
                            evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(model)
            hardware = {"gpus": [{"index": 0, "name": "RTX 5090", "uuid": "GPU-5090",
                                  "driver": "fixture", "total_mib": 32768.0,
                                  "free_mib": 32000.0, "compute_capability": "12.0"}],
                        "packages": {"vllm": "fixture", "torch": "fixture"},
                        "cuda_runtime": {"available": True}, "cuda_visible_devices": None}
            with patch("budian.runtime.detect", return_value=hardware):
                result = preflight(config)
            self.assertEqual(result["expected_environment"]["kv_cache_dtype"], "nvfp4")
            self.assertTrue(any("lacks the Qwen4 SM12x NVFP4" in p for p in result["problems"]))
            with patch("budian.runtime.detect", return_value=hardware), \
                 patch("budian.runtime.installed_qsa_sm12_nvfp4_support", return_value=True):
                compatible = preflight(config)
            self.assertFalse(any("lacks the Qwen4 SM12x NVFP4" in p for p in compatible["problems"]))
            self.assertEqual(value_after(compatible["command"], "--kv-cache-dtype"), "nvfp4")
            config.activation_dtype = 'half'
            with patch("budian.runtime.detect", return_value=hardware), \
                 patch("budian.runtime.installed_qsa_sm12_nvfp4_support", return_value=True):
                wrong_dtype = preflight(config)
            self.assertTrue(any('requires bfloat16' in p for p in wrong_dtype['problems']))


    def test_explicit_engram_config_without_declared_layers_warns_and_is_skipped(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            fixture(model)
            config = Config(auto_fit_context=True, engram_config={"cpu_offload": True},
                            evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(model)
            hardware = {"gpus": [], "packages": {"vllm": "fixture", "torch": None},
                        "cuda_runtime": {"available": False}, "cuda_visible_devices": None}
            with patch("budian.runtime.detect", return_value=hardware):
                result = preflight(config)
            self.assertNotIn("--engram-config", result["command"])
            self.assertTrue(any("engram_config_ignored_without_declared_ngram_layers" in warning
                                for warning in result["warnings"]))
            self.assertTrue(result["expected_environment"]["engram_config_policy"]["ignored"])


class Qwen4CliTests(unittest.TestCase):
    def test_profile_command_is_friendly_without_a_configured_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            Config().save(path)
            result = subprocess.run([sys.executable, "-m", "budian.cli", "--config", str(path), "profile"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "pending_model_configuration")
            self.assertFalse(report["configured"])
            self.assertIsNone(report["profile"])
            self.assertIsNone(report["engine_support"])
            self.assertIn("note", report)

    def test_profile_command_describes_the_declared_target_and_engine_support(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config()
            config.repository.path = qwen4_config(root / "model")
            config.save(root / "config.json")
            with patch("sys.argv", ["oryn", "--config", str(root / "config.json"), "profile"]), \
                 patch("budian.cli.installed_engine_root", return_value=None), \
                 patch("builtins.print") as printed:
                from budian.cli import main
                main()
            report = json.loads(printed.call_args.args[0])
            self.assertEqual(report["status"], "declared_profile")
            self.assertEqual(report["profile_source"], "local_checkpoint")
            self.assertEqual(report["profile"]["name"], "Qwen4-35B-A3B")
            self.assertEqual(report["profile"]["model_type"], "qwen4_moe")
            self.assertTrue(report["profile"]["hybrid"])
            self.assertEqual(report["engine_support"]["provides_support"], False)
            self.assertEqual(report["engine_support"]["reason"], "engine_root_unavailable")
            self.assertEqual(report["engine_support"]["required_image"], "vllm/vllm-openai:qwen4")
            ngram = report["profile"]["ngram_host"]
            self.assertEqual(ngram["elements"], 20_480_000_000)
            self.assertEqual(ngram["embedding_dtype"], "bfloat16")
            self.assertEqual(ngram["host_bytes"], 40_960_000_000)
            self.assertTrue(any("vLLM" in note for note in report["notes"]))


class Qwen4AdaptiveEngineTests(unittest.TestCase):
    """Hardware-adaptive --moe-backend for the declared Qwen4 target."""

    def plan(self, config, capability):
        from test_optimization import gpu
        return resolve(config, {"gpus": [gpu(0, capability, 180000)]})

    def test_sm100_family_defaults_to_deep_gemm_megamoe(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model")
            plan = self.plan(config, "10.0")
            self.assertEqual(plan["options"]["moe_backend"], "deep_gemm_mega_moe")
            self.assertEqual(plan["moe_backend"]["source"], "hardware_adaptive")
            self.assertEqual(plan["moe_backend"]["reason"], "qwen4_target_sm100_family")
            self.assertEqual(plan["moe_backend"]["verification"], "pending_verification")
            self.assertEqual(plan["kernel_dispatch"], "hardware_adaptive_requires_validation")
            argv = command(config, {}, plan)
            self.assertEqual(value_after(argv, "--moe-backend"), "deep_gemm_mega_moe")

    def test_sm100_nvfp4_keeps_native_oracle_auto(self):
        from budian.optimization import adaptive_moe_backend
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / 'model',
                                          quantization_override={'moe': 'nvfp4_per_token'})
            plan = self.plan(config, '10.0')
            selection = adaptive_moe_backend(config, model_profile(config), [gpu(0, '10.0')])
            self.assertEqual(selection['selected'], 'auto')
            self.assertEqual(selection['reason'], 'sm100_nvfp4_native_auto')
            self.assertNotIn('moe_backend', plan['options'])

    def test_sm12x_selects_the_fp4_backend_matching_declared_weights(self):
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            for override, capability, expected in (
                    ({"moe": "mxfp4"}, "12.1", "b12x"),):
                with self.subTest(override=override):
                    config = qwen4_service_config(Path(directory) / f"model-{expected}",
                                                  quantization_override=override)
                    plan = resolve(config, {"gpus": [gpu(0, capability, 48000)]})
                    self.assertEqual(plan["options"]["moe_backend"], expected)
                    self.assertEqual(plan["moe_backend"]["architecture"], "blackwell_sm12x")
                    self.assertEqual(value_after(command(config, {}, plan), "--moe-backend"), expected)
            # No declared 4-bit weights: the engine's own auto selection is kept.
            unknown = qwen4_service_config(Path(directory) / "model-unknown")
            plan = resolve(unknown, {"gpus": [gpu(0, "12.0", 48000)]})
            self.assertNotIn("moe_backend", plan["options"])
            self.assertNotIn("--moe-backend", command(unknown, {}, plan))

    def test_ada_and_explicit_overrides_are_never_rewritten(self):
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            ada = qwen4_service_config(Path(directory) / "model-ada",
                                       quantization_override={"moe": "nvfp4_per_token"})
            plan = resolve(ada, {"gpus": [gpu(0, "8.9", 48000)]})
            self.assertNotIn("moe_backend", plan["options"])
            self.assertNotIn("moe_backend", plan)
            explicit = qwen4_service_config(Path(directory) / "model-explicit", moe_backend="triton")
            for capability in ("10.0", "12.0", "8.9"):
                with self.subTest(capability=capability):
                    plan = resolve(explicit, {"gpus": [gpu(0, capability, 48000)]})
                    self.assertEqual(plan["options"]["moe_backend"], "triton")
                    self.assertEqual(plan["moe_backend"]["source"], "config")
                    self.assertEqual(plan["kernel_dispatch"], "explicit_override_requires_validation")
                    self.assertEqual(value_after(command(explicit, {}, plan), "--moe-backend"), "triton")

    def test_no_hardware_detection_keeps_upstream_auto(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model")
            plan = resolve(config, {"gpus": []})
            self.assertNotIn("moe_backend", plan["options"])
            self.assertNotIn("--moe-backend", command(config, {}, plan))


class Qwen4QuantizationOverrideTests(unittest.TestCase):
    def test_override_serializes_as_the_upstream_quantization_config_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model",
                                          quantization_override={"moe": "mxfp8"})
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertIn("--quantization-config", argv)
            self.assertEqual(json.loads(value_after(argv, "--quantization-config")),
                             {"moe": "mxfp8"})
            # Default off: an unset override never reaches the engine.
            self.assertNotIn("--quantization-config",
                             command(Config(), {}, {"options": {}, "selected_gpus": []}))

    def test_override_only_accepts_known_quantization_tokens(self):
        for value in ({"moe": "mxfp8"}, {"moe": "nvfp4_per_token"}, {"linear": "fp8_per_block"}):
            with self.subTest(value=value):
                self.assertEqual(Config(quantization_override=value).validate().quantization_override, value)
        for kwargs in ({"quantization_override": "mxfp8"}, {"quantization_override": {}},
                       {"quantization_override": {"kv": "fp8"}},
                       {"quantization_override": {"moe": "bogus"}},
                       {"quantization_override": {"moe": 8}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()


class Qwen4ContextCeilingTests(unittest.TestCase):
    def test_explicit_one_million_context_is_accepted_and_bound_into_the_argv(self):
        Config(max_model_len=NATIVE_CONTEXT_CEILING).validate()
        # An explicit value above the historical 264K cap is now valid.
        Config(max_model_len=CONTEXT_LIMIT + 1).validate()
        with self.assertRaises(ValueError):
            Config(max_model_len=NATIVE_CONTEXT_CEILING + 1).validate()
        with tempfile.TemporaryDirectory() as directory:
            config = qwen4_service_config(Path(directory) / "model",
                                          max_model_len=NATIVE_CONTEXT_CEILING)
            argv = command(config, {}, {"options": {}, "selected_gpus": []})
            self.assertEqual(value_after(argv, "--max-model-len"), str(NATIVE_CONTEXT_CEILING))

    def test_auto_fit_keeps_minus_one_and_reports_configured_target(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            config = Config(auto_fit_context=True, evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(model)
            hardware = {"gpus": [], "packages": {"vllm": "fixture", "torch": None},
                        "cuda_runtime": {"available": False}, "cuda_visible_devices": None}
            with patch("budian.runtime.detect", return_value=hardware):
                result = preflight(config)
            plan = result["context_plan"]
            self.assertEqual(plan["target_tokens"], config.max_model_len)
            self.assertEqual(plan["native_context_tokens"], 1048576)
            self.assertEqual(plan["ceiling_tokens"], NATIVE_CONTEXT_CEILING)
            self.assertEqual(plan["mode"], "vllm_kv_auto_fit")
            self.assertEqual(value_after(result["command"], "--max-model-len"), "-1")

    def test_explicit_length_above_native_context_is_reported(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            # A declared target whose checkpoint reports a smaller native context.
            document = json.loads((model / "config.json").read_text())
            document["text_config"]["max_position_embeddings"] = 524288
            (model / "config.json").write_text(json.dumps(document))
            config = Config(max_model_len=600000, evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(model)
            hardware = {"gpus": [], "packages": {"vllm": None, "torch": None}}
            with patch("budian.runtime.detect", return_value=hardware):
                result = preflight(config)
            warnings = [w for w in result["warnings"]
                        if w.startswith("max_model_len_above_profile_native_context")]
            self.assertEqual(len(warnings), 1)
            self.assertIn("600000", warnings[0])
            self.assertIn("524288", warnings[0])


class Qwen4CapabilityWarningTests(unittest.TestCase):
    def run_preflight(self, config, hardware):
        with patch("budian.runtime.detect", return_value=hardware):
            return preflight(config)

    def qwen4_model(self, root):
        from test_core import fixture
        model = root / "model"
        model.mkdir()
        fixture(model)
        qwen4_config(model)
        return model

    def test_host_ram_below_ngram_table_requirement_is_reported_with_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(auto_fit_context=True, evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(self.qwen4_model(root))
            low = {"gpus": [], "packages": {"vllm": None, "torch": None},
                   "host_memory": {"total_bytes": 8 * 2**30, "available_bytes": 6 * 2**30}}
            result = self.run_preflight(config, low)
            warnings = [w for w in result["warnings"] if w.startswith("host_ram_below_ngram_table_requirement")]
            self.assertEqual(len(warnings), 1)
            # The table size follows the checkpoint's declared storage dtype
            # (undeclared -> BF16: 20.48B elements * 2 bytes = 40.96 GB).
            self.assertIn(str(20_480_000_000), warnings[0])
            self.assertIn("bfloat16", warnings[0])
            self.assertIn(str(40_960_000_000), warnings[0])
            self.assertIn(str(40_960_000_000 + 4 * 2**30), warnings[0])
            self.assertIn(str(6 * 2**30), warnings[0])
            enough = dict(low, host_memory={"total_bytes": 128 * 2**30, "available_bytes": 120 * 2**30})
            self.assertFalse(any(w.startswith("host_ram_below_ngram_table_requirement")
                                 for w in self.run_preflight(config, enough)["warnings"]))
            # A checkpoint without a declared host n-gram table is untouched.
            legacy = Config(evidence_path=str(root / "missing-evidence.json"))
            legacy_model = root / "legacy"
            legacy_model.mkdir()
            from test_core import fixture
            fixture(legacy_model)
            legacy.repository.path = str(legacy_model)
            self.assertFalse(any("host_ram_below_ngram_table_requirement" in w
                                 for w in self.run_preflight(legacy, low)["warnings"]))

    def test_non_ram_ple_has_no_resident_ram_requirement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(evidence_path=str(root / 'missing-evidence.json'))
            config.repository.path = str(self.qwen4_model(root))
            low = {'gpus': [], 'packages': {'vllm': None, 'torch': None},
                   'host_memory': {'total_bytes': 8 * 2**30, 'available_bytes': 6 * 2**30}}
            for options, storage in (({'cpu_offload': False}, 'gpu'),
                                     ({'cpu_offload': True, 'disk_offload': True}, 'disk')):
                with self.subTest(storage=storage):
                    config.engram_config = options
                    result = self.run_preflight(config, low)
                    self.assertFalse(any(w.startswith('host_ram_below_ngram_table_requirement')
                                         for w in result['warnings']))
                    self.assertNotIn('host_ngram_requirement', result['expected_environment'])
                    policy = result['expected_environment']['engram_config_policy']
                    self.assertEqual(policy['storage'], storage)
                    self.assertFalse(policy['cpu_offload'])

    def test_kv_budget_warning_reuses_recommendations_concurrency_numbers(self):
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(auto_fit_context=True, evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(self.qwen4_model(root))
            hardware = {"gpus": [gpu(0, "10.0", 32768)], "packages": {"vllm": "fixture", "torch": "fixture"},
                        "cuda_runtime": {"available": True},
                        "host_memory": {"total_bytes": 128 * 2**30, "available_bytes": 120 * 2**30}}
            result = self.run_preflight(config, hardware)
            warnings = [w for w in result["warnings"] if w.startswith("context_exceeds_estimated_kv_budget")]
            self.assertEqual(len(warnings), 1)
            self.assertIn(f"{config.max_model_len} tokens", warnings[0])
            self.assertIn(f"max_num_seqs={config.max_num_seqs}", warnings[0])
            self.assertIn("B/token/sequence", warnings[0])
            self.assertEqual(result["expected_environment"]["context_target"]["tokens"], config.max_model_len)

    def test_context_budget_warning_uses_the_effective_dtype(self):
        # The context-budget estimate must follow the effective
        # dtype instead of the declared NVFP4 byte count.
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(auto_fit_context=True,
                            evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(self.qwen4_model(root))
            hardware = {"gpus": [gpu(0, "12.0", 32768)],
                        "packages": {"vllm": "fixture", "torch": "fixture"},
                        "cuda_runtime": {"available": True},
                        "host_memory": {"total_bytes": 128 * 2**30,
                                        "available_bytes": 120 * 2**30}}
            result = self.run_preflight(config, hardware)
            warnings = [w for w in result["warnings"]
                        if w.startswith("context_exceeds_estimated_kv_budget")]
            self.assertEqual(len(warnings), 1)
            self.assertIn("5689 B/token/sequence", warnings[0])

    def test_preflight_blocks_a_moe_backend_that_cannot_start(self):
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(moe_backend="deep_gemm_mega_moe",
                            evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(self.qwen4_model(root))
            for capability in ("8.9", "12.0"):
                with self.subTest(capability=capability):
                    hardware = {"gpus": [gpu(0, capability, 48000)],
                                "packages": {"vllm": "fixture", "torch": "fixture"},
                                "cuda_runtime": {"available": True}}
                    result = self.run_preflight(config, hardware)
                    self.assertFalse(result["ready"])
                    self.assertTrue(any("moe backend deep_gemm_mega_moe is unsupported"
                                        in problem for problem in result["problems"]))
                    # The explicit value is reported, never silently rewritten.
                    policy = result["execution"]["moe_backend"]
                    self.assertEqual(policy["selected"], "deep_gemm_mega_moe")
                    self.assertTrue(policy["hardware_unsupported"])
                    self.assertEqual(policy["required_capability_majors"], [9, 10])
                    self.assertEqual(result["expected_environment"]["moe_backend_policy"]["selected"],
                                     "deep_gemm_mega_moe")
            sm100 = {"gpus": [gpu(0, "10.0", 180000)],
                     "packages": {"vllm": "fixture", "torch": "fixture"},
                     "cuda_runtime": {"available": True}}
            result = self.run_preflight(config, sm100)
            self.assertFalse(any("moe backend" in problem for problem in result["problems"]))
            self.assertFalse(result["execution"]["moe_backend"].get("hardware_unsupported", False))

    def test_preflight_warns_when_an_explicit_attention_backend_is_ignored(self):
        from test_optimization import gpu
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(attention_backend="FLASHINFER",
                            evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(self.qwen4_model(root))
            hardware = {"gpus": [gpu(0, "12.0", 32000)],
                        "packages": {"vllm": "fixture", "torch": "fixture"},
                        "cuda_runtime": {"available": True}}
            result = self.run_preflight(config, hardware)
            self.assertEqual(result["execution"]["attention_backend_ignored"]["requested"],
                             "FLASHINFER")
            self.assertTrue(any("qwen4_qsa_binds_attention_backend" in warning
                                for warning in result["warnings"]))
            self.assertNotIn("--attention-backend", result["command"])


class Qwen4AutoFitCliTests(unittest.TestCase):
    def test_failed_first_serve_keeps_adaptive_default_for_retry(self):
        from test_core import fixture
        from budian.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            fixture(model)
            qwen4_config(model)
            path = root / 'service.json'
            argv = ['oryn', 'serve', str(model), '--config', str(path)]
            with patch('sys.argv', argv), patch('budian.cli.selected', return_value='vllm'), \
                 patch('budian.cli.preflight', return_value={'ready': False}), \
                 patch('builtins.print'):
                with self.assertRaises(SystemExit):
                    main()
            initial = json.loads(path.read_text())
            self.assertTrue(initial['auto_fit_context'])
            self.assertEqual(initial['max_model_len'], CONTEXT_LIMIT)
            fake = {'ready': True, 'verification_status': 'unverified', 'warnings': []}
            with patch('sys.argv', argv), patch('budian.cli.selected', return_value='vllm'), \
                 patch('budian.cli.preflight', return_value=fake), \
                 patch('budian.worker.run', new_callable=AsyncMock), \
                 patch('builtins.print'), patch.dict(os.environ, {'BUDIAN_API_KEY': 'fixture-key'}):
                main()
            retried = json.loads(path.read_text())
            self.assertTrue(retried['auto_fit_context'])
            self.assertEqual(retried['max_model_len'], CONTEXT_LIMIT)

    def run_fresh_serve(self, model_path, *extra_args):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "service.json"
            argv = ["oryn", "serve", str(model_path), "--config", str(path), *extra_args]
            fake = {"ready": True, "verification_status": "unverified", "warnings": []}
            with patch("sys.argv", argv), patch("budian.cli.selected", return_value="vllm"), \
                 patch("budian.cli.preflight", return_value=fake), \
                 patch("budian.worker.run", new_callable=AsyncMock), \
                 patch("builtins.print"), patch.dict(os.environ, {"BUDIAN_API_KEY": "fixture-key"}):
                from budian.cli import main
                main()
            return json.loads(path.read_text())

    def test_fresh_serve_targets_default_ceiling(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            fixture(model)
            saved = self.run_fresh_serve(qwen4_config(model))
            self.assertTrue(saved["auto_fit_context"])
            self.assertEqual(saved["max_model_len"], CONTEXT_LIMIT)

    def test_explicit_native_context_is_opt_in(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            fixture(model)
            saved = self.run_fresh_serve(qwen4_config(model), "--max-model-len", "1048576")
            self.assertFalse(saved["auto_fit_context"])
            self.assertEqual(saved["max_model_len"], 1048576)

    def test_other_checkpoints_use_default_auto_fit_ceiling(self):
        from test_core import fixture
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            fixture(model)
            (model / "config.json").write_text(json.dumps(
                {"model_type": "other_family", "max_position_embeddings": 2_000_000}))
            saved = self.run_fresh_serve(model)
            self.assertTrue(saved["auto_fit_context"])
            self.assertEqual(saved["max_model_len"], CONTEXT_LIMIT)



if __name__ == "__main__":
    unittest.main()


class Qwen4QuantizationRouteTests(unittest.TestCase):
    def quantized_model(self, root, quantization):
        from test_core import fixture
        model = root / "model"
        model.mkdir()
        fixture(model)
        qwen4_config(model)
        document = json.loads((model / "config.json").read_text())
        document["quantization_config"] = quantization
        document["text_config"]["ple_embedding_dtype"] = "nvfp4"
        (model / "config.json").write_text(json.dumps(document))
        return model

    @staticmethod
    def hardware(capability):
        return {"gpus": [{"index": 0, "name": "synthetic", "uuid": "GPU-fixture",
                          "driver": "fixture", "total_mib": 32768.0, "free_mib": 32000.0,
                          "compute_capability": capability}],
                "packages": {"vllm": "fixture", "torch": "fixture"},
                "cuda_runtime": {"available": True}, "cuda_visible_devices": None}

    def test_preflight_displays_the_declared_fp4_route_as_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.quantized_model(root, {
                "quant_method": "modelopt",
                "quantization": {"quant_algo": "NVFP4",
                                 "quantized_layers": {"model.layers.0.mlp.experts.w13_weight": {
                                     "quant_algo": "NVFP4"}}}})
            config = Config(evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(model)
            with patch("budian.runtime.detect", return_value=self.hardware("12.0")):
                result = preflight(config)
            route = result["quantization_route"]
            self.assertEqual(value_after(result["command"], "--moe-backend"), "b12x")
            self.assertEqual(value_after(result["command"], "--dtype"), "bfloat16")
            self.assertEqual(route["format"], "NVFP4")
            self.assertTrue(route["supported"])
            self.assertTrue(any('decodes it to FP16' in warning for warning in result['warnings']))
            # Never a verified claim: the route matrix only states code facts.
            self.assertTrue(route["pending_verification"])
            self.assertEqual(route["route"], "b12x")
            flags = route["engine_flags"]
            self.assertEqual(flags[flags.index("--moe-backend") + 1], "b12x")
            self.assertEqual(flags[flags.index("--kv-cache-dtype") + 1], "nvfp4")
            self.assertEqual(result["expected_environment"]["quantization_route"], route)
            self.assertTrue(any("quantization_route_pending_verification" in warning
                                for warning in result["warnings"]))

    def test_preflight_names_an_unavailable_declared_4bit_route(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.quantized_model(root, {
                "quant_method": "awq", "bits": 4, "group_size": 128})
            config = Config(evidence_path=str(root / "missing-evidence.json"))
            config.repository.path = str(model)
            with patch("budian.runtime.detect", return_value=self.hardware("8.9")):
                result = preflight(config)
            route = result["quantization_route"]
            self.assertFalse(route["supported"])
            self.assertEqual(route["reason"], "qwen4_exp_has_no_awq_gptq_adapter")
            self.assertTrue(route["pending_verification"])
            self.assertTrue(any("declared_quantization_route_unavailable" in warning
                                for warning in result["warnings"]))

    def test_int4_ple_and_ada_int4_kv_preset_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.quantized_model(root, {"quant_method": "awq", "bits": 4})
            document = json.loads((model / 'config.json').read_text())
            document['text_config'].pop('ple_embedding_dtype', None)
            document['ple_embedding_dtype'] = 'int4'
            (model / 'config.json').write_text(json.dumps(document))
            config = Config(evidence_path=str(root / 'missing-evidence.json'))
            config.repository.path = str(model)
            with patch('budian.runtime.detect', return_value=self.hardware('8.9')):
                result = preflight(config)
            self.assertTrue(any('PLE loader does not support' in item for item in result['problems']))
            self.assertTrue(any('INT4 preset requires' in item for item in result['problems']))

    def test_ada_w4a4_and_online_int4_cannot_silently_use_fp8_kv(self):
        quantizations = (
            {'quant_method': 'compressed-tensors', 'config_groups': {
                'experts': {'weights': {'type': 'int', 'num_bits': 4, 'strategy': 'group', 'group_size': 128},
                            'input_activations': {'type': 'int', 'num_bits': 4}}}},
            {'quant_method': 'online', 'moe': {'weight': 'int4_per_group_32'}},
        )
        for quantization in quantizations:
            with self.subTest(quantization=quantization), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                model = self.quantized_model(root, quantization)
                config = Config(evidence_path=str(root / 'missing-evidence.json'))
                config.repository.path = str(model)
                with patch('budian.runtime.detect', return_value=self.hardware('8.9')):
                    result = preflight(config)
                self.assertTrue(any('INT4 preset requires' in p for p in result['problems']))
                self.assertFalse(result['ready'])

    def test_oryn_rejects_sm12_qsa_fp16_arithmetic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.quantized_model(root, {
                'quant_method': 'modelopt', 'quantization': {'quant_algo': 'NVFP4'}})
            config = Config(evidence_path=str(root / 'missing-evidence.json'), model_identity='oryn')
            config.repository.path = str(model)
            with patch('budian.runtime.detect', return_value=self.hardware('12.0')):
                result = preflight(config)
            self.assertTrue(any('decodes NVFP4 KV to FP16' in p for p in result['problems']))
            self.assertEqual(result['expected_environment']['quantization_engine_environment'], {
                'VLLM_STRICT_QUANT_SCHEME': '1', 'VLLM_B12X_MOE_FP4_FORCE_A16': '0'})
            self.assertFalse(result['ready'])

    def test_oryn_rejects_w4a16_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.quantized_model(root, {'quant_method': 'awq', 'bits': 4})
            config = Config(evidence_path=str(root / 'missing-evidence.json'), model_identity='oryn')
            config.repository.path = str(model)
            with patch('budian.runtime.detect', return_value=self.hardware('8.9')):
                result = preflight(config)
            self.assertTrue(any('W4A16 checkpoint' in p for p in result['problems']))
            self.assertFalse(result['ready'])

    def test_oryn_rejects_unverified_sm100_arithmetic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.quantized_model(root, {
                'quant_method': 'modelopt', 'quantization': {'quant_algo': 'NVFP4'}})
            config = Config(evidence_path=str(root / 'missing-evidence.json'), model_identity='oryn')
            config.repository.path = str(model)
            with patch('budian.runtime.detect', return_value=self.hardware('10.0')):
                result = preflight(config)
            self.assertTrue(any('4-bit trunk and KV arithmetic is not verified' in p
                                for p in result['problems']))
            self.assertFalse(result['ready'])
