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
from budian.speculation import plan, source_support, installed_support
from tools.validate_gpu import engine_kwargs
from test_core import fixture


class SpeculationTests(unittest.TestCase):
    def test_default_is_adaptive_when_mtp_enabled_and_off_otherwise(self):
        config = Config()
        self.assertTrue(config.mtp_adaptive_verification)
        self.assertEqual(plan(config, {}), {"speculative_config": None, "engine_options": {}, "environment": {}, "mode": "disabled"})
        config.mtp_enabled = True
        config.mtp_draft_tokens = 4
        result = plan(config, {})
        self.assertEqual(result["speculative_config"], {"method": "mtp", "num_speculative_tokens": 4, "enable_adaptive_verification": True})
        self.assertEqual(result["environment"]["VLLM_USE_V2_MODEL_RUNNER"], "1")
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
        for runner in ("0", "false", "invalid"):
            with self.assertRaisesRegex(ValueError, "V2_MODEL_RUNNER"):
                plan(config, {"VLLM_USE_V2_MODEL_RUNNER": runner})
        config.mtp_profile_context_len = 512
        self.assertEqual(plan(config, {"VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": "1025"})["environment"]["VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN"], "512")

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

