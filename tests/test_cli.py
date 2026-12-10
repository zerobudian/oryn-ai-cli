import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, AsyncMock
import os

from budian.config import CONTEXT_LIMIT, NATIVE_CONTEXT_CEILING, Config
from budian.cli import main


class CliTests(unittest.TestCase):
    def test_system_prompt_can_be_configured_then_enabled_and_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            Config(system_prompt_enabled=False, system_prompt='').save(path)
            command = [sys.executable, '-m', 'budian.cli', '--config', str(path), 'config', 'set']
            rejected = subprocess.run(command + ['system_prompt_enabled', 'true'], capture_output=True, text=True)
            self.assertEqual(rejected.returncode, 2)
            for key, value in (('system_prompt', 'server fixture'), ('system_prompt_enabled', 'true'),
                               ('system_prompt_enabled', 'false')):
                result = subprocess.run(command + [key, value], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            saved = json.loads(path.read_text())
            self.assertEqual(saved['system_prompt'], 'server fixture')
            self.assertFalse(saved['system_prompt_enabled'])

    def test_ultra_serve_persists_mode_and_explicit_resource_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);model=root/'model';model.mkdir();path=root/'service.json'
            argv=['oryn','serve',str(model),'--config',str(path),'--mode','ultra',
                  '--max-num-seqs','32','--max-model-len','32768',
                  '--gpu-memory-utilization','.8','--admission-max-concurrency','28', '--no-system-prompt']
            with patch('sys.argv',argv), patch.dict(os.environ,BUDIAN_API_KEY='fixture-key'), \
                 patch('budian.cli.preflight',return_value={'ready':True,'verification_status':'unverified','warnings':[]}), \
                 patch('budian.worker.run',new_callable=AsyncMock), patch('builtins.print'):
                main()
            saved=json.loads(path.read_text())
            self.assertEqual(saved['serving_mode'],'ultra')
            self.assertEqual(saved['max_num_seqs'],32)
            self.assertEqual(saved['admission_max_concurrency'],28)
            self.assertEqual(saved['gpu_memory_utilization'],.8)
            self.assertFalse(saved['system_prompt_enabled'])

    def test_new_vllm_config_targets_384k_and_fixed_override_still_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            with patch('sys.argv', ['oryn', '--config', str(path), 'init']), \
                 patch('budian.cli.selected', return_value='vllm'), patch('builtins.print'):
                main()
            saved = json.loads(path.read_text())
            self.assertTrue(saved['auto_fit_context'])
            self.assertEqual(saved['max_model_len'], CONTEXT_LIMIT)
            argv = ['oryn', '--config', str(path), 'serve', directory, '--max-model-len', '8192']
            with patch('sys.argv', argv), patch.dict(os.environ, BUDIAN_API_KEY='fixture-key'), \
                 patch('budian.cli.preflight', return_value={'ready':True,'verification_status':'unverified','warnings':[]}), \
                 patch('budian.worker.run', new_callable=AsyncMock), patch('builtins.print'):
                main()
            saved = json.loads(path.read_text())
            self.assertFalse(saved['auto_fit_context'])
            self.assertEqual(saved['max_model_len'], 8192)

    def test_replacing_oryn_model_defaults_back_to_custom(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'model'
            model.mkdir()
            path = root / 'config.json'
            Config(model_identity='oryn').save(path)
            argv = ['oryn', '--config', str(path), 'serve', str(model)]
            with patch('sys.argv', argv), patch.dict(os.environ, BUDIAN_API_KEY='fixture-key'), \
                 patch('budian.cli.preflight', return_value={'ready': True, 'verification_status': 'unverified', 'warnings': []}), \
                 patch('budian.worker.run', new_callable=AsyncMock), patch('builtins.print'):
                main()
            self.assertEqual(json.loads(path.read_text())['model_identity'], 'custom')

    def test_config_set_model_path_clears_oryn_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            Config(model_identity='oryn').save(path)
            with patch('sys.argv', ['oryn', '--config', str(path), 'config', 'set',
                                    'repository.path', '/tmp/other-model']), patch('builtins.print'):
                main()
            self.assertEqual(json.loads(path.read_text())['model_identity'], 'custom')

    def test_apple_init_uses_native_defaults_without_loading_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'apple.json'
            with patch('sys.argv',['oryn','--config',str(path),'init']), \
                 patch('budian.backends.platform.system',return_value='Darwin'), \
                 patch('budian.backends.platform.machine',return_value='arm64'), patch('builtins.print'):
                main()
            saved=json.loads(path.read_text())
            self.assertEqual(saved['max_num_seqs'],1)
            self.assertEqual(saved['activation_dtype'],'auto')
            self.assertFalse(saved['enable_auto_tool_choice'])
            self.assertEqual(saved['repository']['path'],'')

    def test_explicit_apple_foreground_flags_keep_linux_configuration_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            model=root/'model'
            model.mkdir()
            path=root/'apple.json'
            fake={'ready':True,'verification_status':'unverified','warnings':[]}
            argv=['oryn','serve',str(model),'--config',str(path),'--backend','mlx','--max-model-len','8192','--enable-vision']
            with patch('sys.argv',argv), patch.dict(os.environ,{'BUDIAN_API_KEY':'fixture-key'}), \
                 patch('budian.cli.preflight',return_value=fake), patch('budian.worker.run',new_callable=AsyncMock), patch('builtins.print'):
                main()
            saved=json.loads(path.read_text())
            self.assertEqual(saved['inference_backend'],'mlx')
            self.assertTrue(saved['vision_enabled'])
            self.assertEqual(saved['max_num_seqs'],1)
            self.assertEqual(saved['activation_dtype'],'auto')
            self.assertFalse(saved['enable_auto_tool_choice'])

    def test_duplicate_foreground_serve_does_not_overwrite_running_configuration(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "config.json"
            c = Config(state_dir=str(root / "state"))
            c.repository.path = d
            c.save(path)
            before = path.read_bytes()
            fake = {"ready": True, "verification_status": "unverified", "warnings": []}
            argv = ["oryn", "--config", str(path), "serve", str(root), "--port", "9000"]
            with patch("sys.argv", argv), patch.dict(os.environ, {"BUDIAN_API_KEY": "test"}), \
                 patch("budian.cli.preflight", return_value=fake), \
                 patch("budian.runtime.status", return_value={"running": True, "pid": os.getpid()+100000}), \
                 patch("budian.worker.run", new_callable=AsyncMock) as worker, patch("builtins.print"):
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
                worker.assert_not_called()
            self.assertEqual(path.read_bytes(), before)

    def test_vllm_style_serve_saves_config_and_creates_private_key(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "model"
            model.mkdir()
            path = root / "custom.json"
            fake = {"ready": True, "verification_status": "unverified", "warnings": ["quality not evaluated"]}
            argv = ["budian", "serve", str(model), "--config", str(path), "--max-model-len", "8192", "-tp", "1", "--tool-call-parser", "qwen3_coder",
                    "--max-num-batched-tokens", "1024", "--cudagraph-capture-sizes", "1", "2", "--enforce-eager"]
            with patch("sys.argv", argv), patch.dict(os.environ, {}, clear=True), patch("budian.cli.preflight", return_value=fake), patch("budian.worker.run", new_callable=AsyncMock) as worker, patch("builtins.print"):
                main()
                worker.assert_awaited_once()
                saved = json.loads(path.read_text())
                key_path = Path(saved["state_dir"]) / "api-key"
                self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)
                self.assertNotIn(key_path.read_text().strip(), path.read_text())
                self.assertEqual(saved["served_model_name"], str(model))
                self.assertEqual(saved["max_model_len"], 8192)
                self.assertEqual(saved["tool_call_parser"], "qwen3_coder")
                self.assertEqual(saved["max_num_batched_tokens"], 1024)
                self.assertEqual(saved["cudagraph_capture_sizes"], [1, 2])
                self.assertTrue(saved["enforce_eager"])

    def test_serve_maps_declared_engine_flags_and_binds_environment(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "model"
            model.mkdir()
            from test_core import fixture
            fixture(model)
            path = root / "config.json"
            fake = {"ready": True, "verification_status": "unverified", "warnings": []}
            argv = ["oryn", "serve", str(model), "--config", str(path), "--kv-cache-dtype", "nvfp4",
                    "--indexer-kv-dtype", "fp8", "--trust-remote-code",
                    "--disable-flashinfer-autotune", "--vllm-rust-frontend",
                    "--mtp-index-share", "--mtp-draft-tokens", "3", "--auto-fit-context",
                    "--no-enable-adaptive-verification"]
            with patch("sys.argv", argv), patch.dict(os.environ, {"BUDIAN_API_KEY": "fixture-key"}) as environment, \
                 patch("budian.cli.preflight", return_value=fake), \
                 patch("budian.worker.run", new_callable=AsyncMock), patch("builtins.print"):
                main()
                # The in-process worker inherits this process environment.
                self.assertEqual(environment["VLLM_USE_RUST_FRONTEND"], "1")
            saved = json.loads(path.read_text())
            self.assertEqual(saved["kv_cache_dtype"], "nvfp4")
            self.assertEqual(saved["indexer_kv_dtype"], "fp8")
            self.assertTrue(saved["trust_remote_code"])
            self.assertTrue(saved["disable_flashinfer_autotune"])
            self.assertTrue(saved["vllm_rust_frontend"])
            self.assertTrue(saved["mtp_index_share"])
            self.assertEqual(saved["mtp_draft_tokens"], 3)
            self.assertTrue(saved["auto_fit_context"])

    def test_serve_can_explicitly_disable_declared_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "model"
            model.mkdir()
            from test_core import fixture
            fixture(model)
            path = root / "config.json"
            fake = {"ready": True, "verification_status": "unverified", "warnings": []}
            argv = ["oryn", "serve", str(model), "--config", str(path), "--no-trust-remote-code",
                    "--no-disable-flashinfer-autotune", "--no-vllm-rust-frontend", "--no-mtp-index-share"]
            with patch("sys.argv", argv), patch.dict(os.environ, {"BUDIAN_API_KEY": "fixture-key"}), \
                 patch("budian.cli.preflight", return_value=fake), \
                 patch("budian.worker.run", new_callable=AsyncMock), patch("builtins.print"):
                main()
            saved = json.loads(path.read_text())
            for name in ("trust_remote_code", "disable_flashinfer_autotune", "vllm_rust_frontend",
                         "mtp_index_share"):
                self.assertFalse(saved[name])

    def test_serve_parses_explicit_engram_config_and_rejects_non_object_json(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "model"
            model.mkdir()
            from test_core import fixture
            fixture(model)
            path = root / "config.json"
            fake = {"ready": True, "verification_status": "unverified", "warnings": []}
            argv = ["oryn", "serve", str(model), "--config", str(path), "--max-model-len", "8192",
                    "--engram-config", '{"cpu_offload": true, "embedding_across_dp": false}']
            with patch("sys.argv", argv), patch.dict(os.environ, {"BUDIAN_API_KEY": "fixture-key"}), \
                 patch("budian.cli.preflight", return_value=fake), \
                 patch("budian.worker.run", new_callable=AsyncMock), patch("builtins.print"):
                main()
            saved = json.loads(path.read_text())
            self.assertEqual(saved["engram_config"],
                             {"cpu_offload": True, "embedding_across_dp": False})
            rejected = list(argv)
            rejected[rejected.index("--engram-config") + 1] = "not-json"
            with patch("sys.argv", rejected), patch.dict(os.environ, {"BUDIAN_API_KEY": "fixture-key"}), \
                 patch("budian.cli.preflight", return_value=fake), \
                 patch("budian.worker.run", new_callable=AsyncMock), patch("builtins.print"):
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)

    def test_invalid_config_change_preserves_saved_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "budian.json"
            Config().save(p)
            previous = p.read_bytes()
            r = subprocess.run([sys.executable, "-m", "budian.cli", "--config", str(p), "config", "set", "max_model_len", str(NATIVE_CONTEXT_CEILING + 1)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(p.read_bytes(), previous)
            self.assertIn("error", json.loads(r.stderr))

    def test_configuration_works_without_model_and_reports_type_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "budian.json"
            Config().save(p)
            cmd = [sys.executable, "-m", "budian.cli", "--config", str(p), "config", "set"]
            r = subprocess.run(cmd + ["repository.repo_id", "owner/model"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(json.loads(p.read_text())["repository"]["repo_id"], "owner/model")
            r = subprocess.run(cmd + ["gpu_memory_utilization", "invalid"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertNotIn("Traceback", r.stderr)

    def test_changing_remote_identity_invalidates_download_and_old_pins(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            c = Config()
            c.repository.repo_id = "old/model"
            c.repository.revision = "a" * 40
            c.repository.path = "/old/downloaded/model"
            c.repository.checksums = {"config.json": "b" * 64}
            c.repository.modelscope_repo_id = "old/mirror"
            c.repository.modelscope_revision = "release-old"
            c.repository.modelscope_checksums = {"config.json": "c" * 64}
            c.save(path)
            with patch("sys.argv", ["oryn", "--config", str(path), "config", "set", "repository.repo_id", "new/model"]), patch("builtins.print"):
                main()
            repo = json.loads(path.read_text())["repository"]
            self.assertEqual(repo["repo_id"], "new/model")
            self.assertEqual(repo["path"], "")
            self.assertEqual(repo["revision"], "")
            self.assertEqual(repo["checksums"], {})
            self.assertEqual(repo["modelscope_repo_id"], "")
            self.assertEqual(repo["modelscope_checksums"], {})
