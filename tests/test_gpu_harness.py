"""CPU-only GPU-harness configuration tests; no device execution."""
import json
from pathlib import Path
import tempfile
import unittest

from budian.config import Config
from budian.optimization import resolve
from test_optimization import gpu
from tools.validate_gpu import acceptance_prompts, engine_kwargs, engine_environment


class GpuHarnessTests(unittest.TestCase):
    def test_harness_uses_production_cpu_mtp_policy_and_keeps_experiment_off(self):
        from budian.av_cpu import environment
        c=Config(mtp_enabled=True, mtp_draft_tokens=1)
        for capability in ('12.0','8.9','8.0'):
            p=resolve(c, {'gpus':[gpu(0,capability)]})
            env=engine_environment(c,p)
            self.assertEqual(env['ORYN_AV_CPU_COST_OPTIMIZATION'],'1' if capability=='12.0' else '0')
            self.assertEqual(env['ORYN_AV_CPU_COST_OPTIMIZATION'],environment(c,p)['ORYN_AV_CPU_COST_OPTIMIZATION'])
            self.assertEqual(env['ORYN_MTP_NONBLOCKING_D2H'],'0')
        c.mtp_cpu_cost_optimization=False
        self.assertEqual(engine_environment(c,resolve(c,{'gpus':[gpu(0,'12.0')]}))['ORYN_AV_CPU_COST_OPTIMIZATION'],'0')
    def test_engine_settings_match_architecture_and_runtime_features(self):
        config = Config(vision_enabled=True, mtp_enabled=True, mtp_draft_tokens=2,
                        kv_cache_dtype="bfloat16", cudagraph_capture_sizes=[3, 6, 12])
        config.repository.path = "/local/synthetic"
        plan = resolve(config, {"gpus": [gpu(0, "12.0")]})
        kwargs = engine_kwargs(config, plan)
        self.assertEqual(kwargs["model"], config.repository.path)
        self.assertEqual(kwargs["dtype"], "bfloat16")
        self.assertEqual(kwargs["kv_cache_dtype"], "auto")
        self.assertEqual(kwargs["mm_processor_cache_gb"], 0)
        self.assertEqual(kwargs['limit_mm_per_prompt'],
                         {'image': config.vision_max_images, 'video': config.vision_max_videos})
        from budian.runtime import command
        argv=command(config,{},plan)
        self.assertEqual(json.loads(argv[argv.index('--limit-mm-per-prompt')+1]),kwargs['limit_mm_per_prompt'])
        self.assertEqual(kwargs["cudagraph_capture_sizes"], [3, 6, 12])
        self.assertTrue(kwargs["enable_chunked_prefill"])
        self.assertTrue(kwargs["enable_prefix_caching"])
        self.assertEqual(kwargs["speculative_config"], {"method": "mtp", "num_speculative_tokens": 2, "enable_adaptive_verification": True})
        self.assertEqual(kwargs["compilation_config"], {"cudagraph_mode": "FULL_AND_PIECEWISE"})
        self.assertNotIn("enable_log_requests", kwargs)  # AsyncEngineArgs only; offline LLM has no API logger.
        self.assertTrue(kwargs["disable_log_stats"])

    def test_portable_engine_settings_do_not_invent_architecture_options(self):
        config = Config(performance_profile="portable", activation_dtype="half", kv_cache_dtype="fp8")
        kwargs = engine_kwargs(config, resolve(config, {"gpus": [gpu(0, "8.0")]}))
        self.assertEqual(kwargs["kv_cache_dtype"], "fp8")
        for name in ("cudagraph_capture_sizes", "enable_chunked_prefill", "speculative_config", "mm_processor_cache_gb", "limit_mm_per_prompt"):
            self.assertNotIn(name, kwargs)

    def test_acceptance_cases_check_exact_context_and_reject_images(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [1, 2, 3, 4]
        config = Config(max_model_len=8, max_output_tokens=4)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cases.jsonl"
            row = {"messages": [{"role": "user", "content": "fixture"}], "input_tokens": 4}
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(acceptance_prompts(path, Tokenizer(), config, 4), [{"prompt_token_ids": [1, 2, 3, 4]}])
            for budget in (0, -1, 5, True):
                with self.assertRaises(ValueError):
                    acceptance_prompts(path, Tokenizer(), config, budget)
            row["input_tokens"] = True
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "positive integer"):
                acceptance_prompts(path, Tokenizer(), config, 4)
            row["input_tokens"] = 5
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "context budget"):
                acceptance_prompts(path, Tokenizer(), config, 4)
            row["input_tokens"] = 4
            row["messages"][0]["content"] = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,fixture"}}]
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "text only"):
                acceptance_prompts(path, Tokenizer(), config, 4)
