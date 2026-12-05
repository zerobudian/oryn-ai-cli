import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, AsyncMock
from types import SimpleNamespace

from budian.cli import main
from budian.config import Config, load
from budian.runtime import command, preflight
from budian.speculation import plan, source_support, installed_support, source_family_support
from tools.validate_gpu import engine_kwargs
from test_core import fixture


class SpeculationTests(unittest.TestCase):
    def test_default_is_adaptive_when_mtp_enabled_and_off_otherwise(self):
        config = Config()
        self.assertTrue(config.mtp_adaptive_verification)
        default_plan = plan(config, {})
        self.assertEqual(default_plan['mode'], 'disabled')
        self.assertEqual(default_plan['selection']['reason'], 'model_not_configured')
        config.mtp_enabled = True
        config.mtp_draft_tokens = 4
        result = plan(config, {})
        self.assertEqual(result["speculative_config"], {"method": "mtp", "num_speculative_tokens": 4, "enable_adaptive_verification": True})
        # Model Runner V2 is upstream's only runner; the removed env is neither
        # required nor emitted any more.
        self.assertNotIn("VLLM_USE_V2_MODEL_RUNNER", result["environment"])
        self.assertEqual(result["environment"]["VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN"], "8192")
        config.mtp_adaptive_verification = False
        self.assertEqual(plan(config, {"VLLM_USE_V2_MODEL_RUNNER": "0"}), {
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 4}, "engine_options": {}, "environment": {}, "mode": "fixed"})

    def test_profile_bounds_and_environment_are_explicit(self):
        config = Config(mtp_enabled=True, max_model_len=1024)
        inherited = {"OTHER_SECRET": "never include"}
        result = plan(config, inherited)
        self.assertEqual(inherited, {"OTHER_SECRET": "never include"})
        self.assertEqual(result["environment"]["VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN"], "1024")
        self.assertNotIn("OTHER_SECRET", result["environment"])
        for value in ("0", "-1", "1025", "1.5", "NaN"):
            with self.assertRaises(ValueError):
                plan(config, {"VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": value})
        # Unset or redundant "1" no longer gate adaptive verification; only an
        # explicit "0" is honored as a deliberate execution override.
        self.assertEqual(plan(config, {"VLLM_USE_V2_MODEL_RUNNER": "1"})["mode"], "adaptive")
        override = plan(config, {"VLLM_USE_V2_MODEL_RUNNER": "0"})
        self.assertEqual(override["mode"], "fixed")
        self.assertEqual(override["adaptive_disabled"],
                         "explicit_execution_override_incompatible_with_adaptive_mtp")
        self.assertEqual(override["adaptive_note"], "model_runner_v1_removed_upstream")
        self.assertNotIn("enable_adaptive_verification", override["speculative_config"])
        self.assertEqual(plan(config, {})["mode"], "adaptive")
        config.mtp_profile_context_len = 512
        self.assertEqual(plan(config, {"VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": "1025"})["environment"]["VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN"], "512")

    def test_qwen4_adaptive_is_family_owned_and_not_v2_env_dependent(self):
        import struct
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(); config.repository.path = str(root)
            model = {'model_type': 'qwen4_moe',
                     'text_config': {'model_type': 'qwen4_moe_text', 'hidden_size': 2048,
                                     'num_hidden_layers': 4, 'num_attention_heads': 16,
                                     'num_key_value_heads': 2, 'head_dim': 256,
                                     'max_position_embeddings': 1048576, 'vocab_size': 248320,
                                     'layer_types': ['linear_attention', 'linear_attention',
                                                     'linear_attention', 'full_attention'],
                                     'mtp_num_hidden_layers': 1}}
            (root / 'config.json').write_text(json.dumps(model))
            names = ['mtp.fc.weight', 'mtp.norm.weight', 'mtp.pre_fc_norm_hidden.weight',
                     'mtp.pre_fc_norm_embedding.weight', 'mtp.layers.0.self_attn.q_proj.weight',
                     'mtp.layers.0.mlp.gate_proj.weight']
            header = {name: {'dtype': 'BF16', 'shape': [1], 'data_offsets': [2 * i, 2 * i + 2]}
                      for i, name in enumerate(names)}
            raw = json.dumps(header).encode()
            (root / 'model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + b'\0' * (2 * len(names)))
            with patch('budian.speculation.installed_family_support', return_value=True):
                for environ in ({}, {'VLLM_USE_V2_MODEL_RUNNER': '0'}, {'VLLM_USE_V2_MODEL_RUNNER': '1'}):
                    result = plan(config, environ)
                    self.assertEqual(result['mode'], 'fixed')
                    self.assertEqual(result['adaptive_disabled'], 'qsa_pending_verification')
                    self.assertNotIn('enable_adaptive_verification', result['speculative_config'])

    def test_auto_detection_requires_declared_layers_complete_groups_and_vllm_loader(self):
        import struct
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config=Config(); config.repository.path=str(root)
            model={'model_type':'qwen3_5_text','mtp_num_hidden_layers':1}
            (root/'config.json').write_text(json.dumps(model))
            names=['mtp.fc.weight','mtp.norm.weight','mtp.pre_fc_norm_hidden.weight',
                   'mtp.pre_fc_norm_embedding.weight','mtp.layers.0.self_attn.q_proj.weight',
                   'mtp.layers.0.mlp.gate_proj.weight']
            def write_weights(items):
                header={name:{'dtype':'BF16','shape':[1],'data_offsets':[2*i,2*i+2]} for i,name in enumerate(items)}
                raw=json.dumps(header).encode()
                (root/'model.safetensors').write_bytes(struct.pack('<Q',len(raw))+raw+b'\0'*(2*len(items)))
            write_weights(names)
            with patch('budian.speculation.installed_support',return_value=True), \
                 patch('budian.speculation.installed_family_support',return_value=True):
                with patch('budian.model.digest',side_effect=AssertionError('auto probe must not hash tokenizer files')):
                    actual=plan(config,{})
                self.assertEqual(actual['mode'],'adaptive')
                self.assertTrue(actual['selection']['enabled'])
                self.assertEqual(actual['selection']['evidence'],'structural_only_not_quality_or_speedup')
                cmd = command(config,{}, {'options':{},'selected_gpus':[]})
                self.assertEqual(json.loads(cmd[cmd.index('--speculative-config')+1])['method'],'mtp')
                self.assertEqual(engine_kwargs(config, {'options':{},'problems':[]})['speculative_config']['method'],'mtp')
                from dataclasses import replace
                from budian.optimization import tuning_grid
                from test_optimization import gpu
                config.enforce_eager=True
                for item in tuning_grid(config, {'gpus':[gpu(0,'12.0')]})['candidates']:
                    self.assertEqual(plan(replace(config, **item['settings']), {})['mode'], 'disabled')
                config.enforce_eager=None
                write_weights(names[:-1])
                self.assertEqual(plan(config,{})['selection']['reason'],'native_mtp_weight_groups_missing')
                write_weights(names[:-1]+['mtp.layers.0.mlp.gate_proj.weight_scale'])
                self.assertEqual(plan(config,{})['selection']['reason'],'native_mtp_weight_groups_missing')
                write_weights(names)
                (root/'adapter_config.json').write_text('{}')
                self.assertEqual(plan(config,{})['selection']['reason'],'merged_checkpoint_required')
                (root/'adapter_config.json').unlink()
                self.assertEqual(plan(config,{'VLLM_USE_V2_MODEL_RUNNER':'0'})['mode'],'disabled')
                config.mtp_enabled=False
                self.assertEqual(plan(config,{})['mode'],'disabled')
            config.mtp_enabled=None
            with patch('budian.speculation.installed_support',return_value=True), \
                 patch('budian.speculation.installed_family_support',return_value=False):
                self.assertEqual(plan(config,{})['selection']['reason'],'inspected_model_mtp_loader_unavailable')
            with patch('budian.speculation.installed_support',return_value=False), \
                 patch('budian.speculation.installed_family_support',return_value=True):
                self.assertEqual(plan(config,{})['selection']['reason'],'inspected_native_framework_support_unavailable')
                config.mtp_adaptive_verification=False
                self.assertEqual(plan(config,{})['mode'],'fixed')

    def test_hybrid_attention_forces_fixed_depth_mtp(self):
        import struct
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = Config(); config.repository.path = str(root)
            model = {'model_type': 'qwen3_5_text', 'mtp_num_hidden_layers': 1,
                     'layer_types': ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention']}
            (root / 'config.json').write_text(json.dumps(model))
            names = ['mtp.fc.weight', 'mtp.norm.weight', 'mtp.pre_fc_norm_hidden.weight',
                     'mtp.pre_fc_norm_embedding.weight', 'mtp.layers.0.self_attn.q_proj.weight',
                     'mtp.layers.0.mlp.gate_proj.weight']
            header = {name: {'dtype': 'BF16', 'shape': [1], 'data_offsets': [2 * i, 2 * i + 2]}
                      for i, name in enumerate(names)}
            raw = json.dumps(header).encode()
            (root / 'model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + b'\0' * (2 * len(names)))
            with patch('budian.speculation.installed_support', return_value=True), \
                 patch('budian.speculation.installed_family_support', return_value=True):
                result = plan(config, {})
            self.assertEqual(result['mode'], 'fixed')
            self.assertEqual(result['adaptive_disabled'], 'hybrid_attention_backend')
            self.assertNotIn('enable_adaptive_verification', result['speculative_config'])
            self.assertTrue(result['selection']['hybrid_attention'])
            self.assertEqual(result['environment'], {})

    def test_explicit_mtp_override_also_stays_fixed_for_hybrid_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = {'model_type': 'qwen3_5_text', 'mtp_num_hidden_layers': 1,
                     'layer_types': ['linear_attention', 'full_attention']}
            (root / 'config.json').write_text(json.dumps(model))
            # An explicit override without any model metadata keeps full control.
            config = Config(mtp_enabled=True, mtp_draft_tokens=2)
            self.assertEqual(plan(config, {})['speculative_config'].get('enable_adaptive_verification'), True)
            config.repository.path = str(root)
            result = plan(config, {})
            self.assertEqual(result['mode'], 'fixed')
            self.assertEqual(result['adaptive_disabled'], 'hybrid_attention_backend')
            self.assertNotIn('enable_adaptive_verification', result['speculative_config'])
            # A non-hybrid explicit override keeps adaptive verification.
            (root / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5_text',
                                                          'layer_types': ['full_attention']}))
            result = plan(config, {})
            self.assertEqual(result['mode'], 'adaptive')
            self.assertTrue(result['speculative_config']['enable_adaptive_verification'])

    def test_locked_upstream_contains_the_audited_model_loaders(self):
        upstream = os.environ.get('ORYN_VLLM_SOURCE')
        root = Path(upstream) / 'vllm' if upstream else Path('/workspace/vllm-source/vllm-ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77/vllm')
        if upstream and not root.is_dir():
            self.fail('configured upstream source is unavailable')
        if not root.is_dir():
            self.skipTest('fixed upstream source unavailable')
        for family in ('qwen3_5','qwen3_5_text','qwen3_5_moe','qwen3_5_moe_text','qwen3_next'):
            with self.subTest(family=family):
                self.assertTrue(source_family_support(root,family))

    def test_auto_loader_probe_requires_executable_registry_and_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); models=root/'model_executor/models'; models.mkdir(parents=True)
            (root/'config').mkdir()
            registry=models/'registry.py'; loader=models/'qwen3_5_mtp.py'; speculative=root/'config/speculative.py'
            registry.write_text("mapping={'Qwen3_5MTP': ('qwen3_5_mtp', 'Qwen3_5MTP')}\n")
            loader.write_text('class Qwen3_5MTP:\n    pass\n')
            speculative.write_text("types=('qwen3_5_text', 'Qwen3_5MTP', 'mtp')\n")
            self.assertTrue(source_family_support(root,'qwen3_5_text'))
            registry.write_text("# 'Qwen3_5MTP': ('qwen3_5_mtp', 'Qwen3_5MTP')\n")
            self.assertFalse(source_family_support(root,'qwen3_5_text'))

    def test_config_validation_migration_and_manual_opt_out(self):
        for kwargs in ({"mtp_adaptive_verification": "true"}, {"mtp_profile_context_len": True},
                       {"mtp_profile_context_len": 0}, {"mtp_profile_context_len": 131073},
                       {"mtp_enabled": True, "enforce_eager": True}):
            with self.assertRaises(ValueError):
                Config(**kwargs).validate()
        Config(mtp_enabled=True, mtp_adaptive_verification=False, enforce_eager=True).validate()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.json"
            path.write_text('{"mtp_enabled":true,"mtp_draft_tokens":2}')
            self.assertTrue(load(path).mtp_adaptive_verification)
            c = load(path)
            c.mtp_adaptive_verification = False
            c.save(path)
            self.assertFalse(load(path).mtp_adaptive_verification)

    def test_server_and_offline_pass_identical_native_configuration(self):
        config = Config(mtp_enabled=True, mtp_draft_tokens=4)
        execution = {"options": {}, "problems": []}
        with patch.dict(os.environ, {}, clear=True):
            cmd = command(config, {}, execution)
            offline = engine_kwargs(config, execution)
        self.assertEqual(json.loads(cmd[cmd.index("--speculative-config") + 1]), offline["speculative_config"])
        self.assertEqual(json.loads(cmd[cmd.index("--compilation-config") + 1]), offline["compilation_config"])
        self.assertNotIn("synthetic_acceptance_rates", str(cmd))
        self.assertNotIn("rejection_sample_method", str(cmd))

    def test_preflight_rejects_missing_native_support_and_binds_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture(Path(temporary))
            config = Config(mtp_enabled=True)
            config.repository.path = temporary
            hardware = {"gpus": [], "packages": {"vllm": "fixture", "torch": None}}
            with patch.dict(os.environ, {}, clear=True), patch("budian.runtime.detect", return_value=hardware), patch("budian.runtime.installed_support", return_value=False):
                report = preflight(config)
            self.assertTrue(any("adaptive verification support" in p for p in report["problems"]))
            self.assertEqual(report["expected_environment"]["mtp_plan"]["mode"], "adaptive")
            self.assertIn("verification missing: mtp_adaptive_quality", report["warnings"])

    def test_preflight_requires_ninja_when_flashinfer_sampling_is_installed(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture(Path(temporary))
            config = Config()
            config.repository.path = temporary
            hardware = {"gpus": [], "packages": {"vllm": "fixture", "torch": None}}
            from types import SimpleNamespace
            with patch.dict(os.environ, {}, clear=True), \
                 patch("budian.runtime.detect", return_value=hardware), \
                 patch("budian.runtime.installed_support", return_value=True), \
                 patch("budian.runtime.importlib.util.find_spec", return_value=SimpleNamespace()), \
                 patch("budian.runtime.shutil.which", return_value=None):
                report = preflight(config)
            self.assertTrue(any("ninja" in p for p in report["problems"]))
            with patch.dict(os.environ, {}, clear=True), \
                 patch("budian.runtime.detect", return_value=hardware), \
                 patch("budian.runtime.installed_support", return_value=True), \
                 patch("budian.runtime.importlib.util.find_spec", return_value=SimpleNamespace()), \
                 patch("budian.runtime.shutil.which", return_value="/opt/venv/bin/ninja"):
                report = preflight(config)
            self.assertFalse(any("ninja" in p for p in report["problems"]))
            with patch.dict(os.environ, {}, clear=True), \
                 patch("budian.runtime.detect", return_value=hardware), \
                 patch("budian.runtime.installed_support", return_value=True), \
                 patch("budian.runtime.importlib.util.find_spec", return_value=None), \
                 patch("budian.runtime.shutil.which", return_value=None):
                report = preflight(config)
            self.assertFalse(any("ninja" in p for p in report["problems"]))

    def test_cli_flags_are_persisted(self):
        with tempfile.TemporaryDirectory() as temporary:
            model, path = Path(temporary) / "model", Path(temporary) / "config.json"
            model.mkdir()
            fixture(model)
            fake = {"ready": True, "verification_status": "unverified", "warnings": []}
            argv = ["oryn", "serve", str(model), "--config", str(path), "--enable-mtp", "--mtp-draft-tokens", "4", "--no-enable-adaptive-verification", "--mtp-profile-context-len", "1024"]
            with patch("sys.argv", argv), patch.dict(os.environ, {}, clear=True), patch("budian.cli.preflight", return_value=fake), patch("budian.worker.run", new_callable=AsyncMock), patch("builtins.print"):
                main()
            config = load(path)
            self.assertTrue(config.mtp_enabled)
            self.assertFalse(config.mtp_adaptive_verification)
            self.assertEqual(config.mtp_draft_tokens, 4)
            self.assertEqual(config.mtp_profile_context_len, 1024)

    def test_source_probe_does_not_confuse_old_flag_with_generic_mtp_support(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config").mkdir()
            (root / "config/speculative.py").write_text('class SpeculativeConfig:\n    enable_adaptive_verification: bool = False\n')
            self.assertFalse(source_support(root))

    def test_editable_source_install_is_detected_without_importing_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config").mkdir()
            folder = root / "v1/worker/gpu/spec_decode"
            folder.mkdir(parents=True)
            (root / "config/speculative.py").write_text('class SpeculativeConfig:\n    enable_adaptive_verification: bool = False\n')
            (folder / "adaptive_verification.py").write_text('')
            (folder / "speculator.py").write_text('OnlineAcceptanceEstimator\nself.use_acceptance_estimator = self.enable_adaptive_verification\n')
            distribution = SimpleNamespace(locate_file=lambda name: root / "metadata_only" / name)
            with patch("budian.speculation.importlib.metadata.distribution", return_value=distribution), patch("budian.speculation.importlib.util.find_spec", return_value=SimpleNamespace(origin=str(root / "__init__.py"))):
                self.assertTrue(installed_support())

