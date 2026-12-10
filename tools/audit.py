"""Repeatable CPU/code audit. Scanners do not certify GPU kernels or model quality."""
import argparse
import ast
import compileall
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.speculation import source_support


def source_contract(root):
    contracts = {
        "vllm/model_executor/layers/quantization/modelopt.py": {
            "ModelOptMxFp8Config": ["is_checkpoint_mxfp8_serialized", "kv_cache_quant_algo", "exclude_modules", "moe_quant_algo"],
            "ModelOptMxFp8FusedMoE": ["quant_config", "moe_config"],
            "build_linear_method": ["config", "algo", "prefix"],
            "ModelOptLinearMethod": ["spec", "ctx", "format_scheme"],
        },
        "vllm/model_executor/layers/quantization/mxfp4.py": {"Mxfp4MoEMethod": ["moe", "activation_key"]},
    }
    results = []
    for filename, names in contracts.items():
        tree = ast.parse((root / filename).read_text())
        for name, expected in names.items():
            node = next(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
            method = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__") if isinstance(node, ast.ClassDef) else node
            actual = [a.arg for a in method.args.args if a.arg != "self"]
            results.append({"symbol": name, "expected": expected, "actual": actual, "matched": actual == expected})
    cache = (root / "vllm/entrypoints/serve/dev/cache/api_router.py").read_text()
    results.append({"symbol": "prefix reset response success boolean", "matched": '"success": bool(success)' in cache})
    mxfp4 = (root / "vllm/model_executor/layers/quantization/mxfp4.py").read_text()
    results.append({"symbol": "MXFP4 selection attributes before weight allocation",
                    "matched": all(s in mxfp4 for s in ("self.mxfp4_backend, self.experts_cls", "self.is_k3_situ_aiter"))})
    args = (root / "vllm/engine/arg_utils.py").read_text()
    results.append({"symbol": "cudagraph capture size CLI", "matched": '"--cudagraph-capture-sizes"' in args})
    results.append({'symbol': 'multimodal image-count CLI and EngineArgs contract',
                    'matched': '"--limit-mm-per-prompt"' in args and 'limit_mm_per_prompt:' in args
                    and 'limit_mm_per_prompt=self.limit_mm_per_prompt' in args})
    linear = (root / "vllm/model_executor/layers/linear.py").read_text()
    results.append({"symbol": "linear loader-v2 registration", "matched": "def register_weight_loader_v2_supported_method" in linear})
    results.append({"symbol": "generic MTP adaptive verification flag and online estimator", "matched": source_support(root / "vllm")})
    routers = (root / "vllm/entrypoints/launchers/api_server/routers.py").read_text()
    results.append({"symbol": "cache handlers require development mode upstream; private cache bridge is necessary",
                    "matched": "if envs.VLLM_SERVER_DEV_MODE:" in routers and "register_vllm_dev_api_routers(app)" in routers})
    tokenize = (root / 'vllm/entrypoints/serve/tokenize/serving.py').read_text()
    results.append({'symbol': 'tokenize renders actual chat/tools with cache bypass and returns count/context',
                    'matched': all(x in tokenize for x in ('preprocess_chat(', 'tool_dicts=tool_dicts',
                                  'skip_mm_cache=True', 'count=len(input_ids)', 'max_model_len=self.model_config.max_model_len'))})
    kv_plan = (root / 'vllm/v1/core/kv_cache_planning.py').read_text()
    engine_client = (root / 'vllm/v1/engine/core_client.py').read_text()
    model_list = (root / 'vllm/entrypoints/openai/models/serving.py').read_text()
    results.append({'symbol': 'native auto-fit uses actual worker KV budgets and publishes the fitted limit',
                    'matched': 'original_max_model_len == -1' in kv_plan and '_auto_fit_max_model_len(' in kv_plan
                    and 'vllm_config.model_config.max_model_len = auto_fit_max' in kv_plan
                    and 'response.max_model_len' in engine_client
                    and 'max_model_len = self.model_config.max_model_len' in model_list
                    and 'max_model_len=max_model_len' in model_list})
    pool = (root / 'vllm/v1/core/block_pool.py').read_text()
    results.append({'symbol': 'native free-block LRU preserves active refcounts and owns eviction',
                    'matched': all(x in pool for x in ('if block.ref_cnt == 0:', 'self.free_block_queue.remove(block)',
                                  'self._maybe_evict_cached_block(block)', 'blocks_to_evict_last.append(block)'))})
    metrics = (root / 'vllm/v1/metrics/loggers.py').read_text()
    metric_stats = (root / 'vllm/v1/metrics/stats.py').read_text()
    results.append({'symbol': 'native token counters and cached-inclusive prompt accounting',
                    'matched': all(s in metrics for s in ('name="vllm:prompt_tokens"',
                                  'name="vllm:generation_tokens"',
                                  'counter_prompt_tokens[engine_idx].inc(iteration_stats.num_prompt_tokens)'))
                    and all(s in metric_stats for s in ('return self.prompt_token_stats.total',
                            'self.total += prefill_stats.num_prompt_tokens',
                            'self.cached_tokens += prefill_stats.num_cached_tokens'))})
    av = (root / 'vllm/v1/worker/gpu/spec_decode/adaptive_verification.py').read_text()
    results.append({'symbol': 'CPU single-step AV optimization exact original file hash',
                    'matched': hashlib.sha256(av.encode()).hexdigest() == json.loads(
                        (Path(__file__).resolve().parents[1] / 'budian/patches/av-cpu-costs.json').read_text())['original_sha256']})
    awq = (root / 'vllm/model_executor/layers/quantization/auto_awq.py').read_bytes()
    results.append({'symbol': 'experimental SM89 AWQ repack exact original file hash',
                    'matched': hashlib.sha256(awq).hexdigest() == json.loads(
                        (Path(__file__).resolve().parents[1] / 'budian/patches/awq-sm89-chunked.json').read_text())['original_sha256']})
    results.append({'symbol': 'experimental AWQ MoE channel allocation exact original file hash',
                    'matched': hashlib.sha256(awq).hexdigest() == json.loads(
                        (Path(__file__).resolve().parents[1] / 'budian/patches/awq-moe-channel.json').read_text())['original_sha256']})
    manager = (root / 'vllm/v1/kv_offload/cpu/manager.py').read_text()
    policy = (root / 'vllm/v1/kv_offload/cpu/policies/lru.py').read_text()
    offload_scheduler = (root / 'vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py').read_text()
    results.append({'symbol': 'per-session KV: block ids invalidate every alias without freeing active blocks',
                    'matched': all(x in pool for x in (
                        'cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}',
                        'def evict_blocks(self, block_ids: set[int]) -> None:',
                        'def _remove_cached_block_hashes'))})
    results.append({'symbol': 'per-session KV: CPU tier exposes no public per-key removal',
                    'matched': all(x in manager for x in (
                        'def reset_cache(self) -> None:', 'def _free_chunk(',
                        'self._num_evictable_cache_chunks', 'self._policy.evict('))
                    and all(x in policy for x in (
                        'def remove(self, key: OffloadKey) -> None:', 'def evict('))})
    results.append({'symbol': 'per-session KV: manager callbacks run at scheduler safe points',
                    'matched': all(x in offload_scheduler for x in (
                        'self.manager.on_schedule_end(', 'self.manager.prepare_load(',
                        'self.manager.commit_hits(', 'self.manager.on_step_end(',
                        'self.manager.on_request_finished('))})
    cpu_spec = (root / 'vllm/v1/kv_offload/cpu/spec.py').read_text()
    spec_factory = (root / 'vllm/v1/kv_offload/factory.py').read_text()
    results.append({'symbol': 'per-session KV: out-of-tree spec extends CPUOffloadingSpec',
                    'matched': 'class CPUOffloadingSpec(OffloadingSpec):' in cpu_spec
                    and 'def get_manager(' in cpu_spec})
    results.append({'symbol': 'per-session KV: offloading spec can be loaded from a module path',
                    'matched': 'spec_module_path = extra_config.get("spec_module_path")' in spec_factory
                    and 'getattr(spec_module, spec_name)' in spec_factory})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--test-python", default=sys.executable)
    parser.add_argument("--upstream")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checks = {"bytecode_compile": compileall.compile_dir(root / "budian", quiet=1)}
    archives = []
    for spec in json.loads((root / "upstream/SOURCES.json").read_text())["sources"]:
        path = (root / "upstream" / spec["archive"]).resolve()
        if not path.is_relative_to(root / "upstream"):
            raise ValueError("unsafe upstream archive path")
        matched = path.is_file() and path.stat().st_size == spec["bytes"] and hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
        archives.append({"archive": spec["archive"], "sha256": spec["sha256"], "matched": matched})
    checks['upstream_archives'] = bool(archives) and all(x['matched'] for x in archives)
    commands = {"ruff": [sys.executable, "-m", "ruff", "check", "budian", "tools", "tests", "--select", "F,E9", "--output-format", "json"],
                "bandit": [sys.executable, "-m", "bandit", "-r", "budian", "-f", "json", "-q"],
                "tests": [args.test_python, str(root / "tools/run_tests.py"),
                          "--summary", str(output / "tests-summary.json")]}
    for label, command in commands.items():
        env = dict(os.environ)
        if label == 'tests' and args.upstream:
            env['ORYN_VLLM_SOURCE'] = str(Path(args.upstream).resolve())
            env['VLLM_NEW_SNAPSHOT'] = str(Path(args.upstream).resolve())
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=300, env=env)
        (output / (label + (".json" if label != "tests" else ".txt"))).write_text(result.stdout if label != "tests" else result.stdout + result.stderr)
        if label != "bandit":
            checks[label] = result.returncode == 0
        else:
            raw = json.loads(result.stdout)
            checks["bandit_executed"] = "results" in raw and not raw.get("errors")
            checks["bandit_high_findings"] = sum(x["issue_severity"] == "HIGH" for x in raw["results"])
    result = subprocess.run([args.test_python, str(root / "tools/validate_boundaries.py"),
                             "--output", str(output / "request-boundaries.json")],
                            cwd=root, capture_output=True, text=True, timeout=60)
    (output / 'request-boundaries.txt').write_text(result.stdout + result.stderr)
    checks['request_boundaries'] = result.returncode == 0
    contracts = source_contract(Path(args.upstream)) if args.upstream else []
    if contracts:
        checks["source_contract"] = all(r["matched"] for r in contracts)
        result = subprocess.run([args.test_python, str(root / "tools/validate_adaptive_cpu.py"),
                                 "--upstream", args.upstream, "--output", str(output / "adaptive-cpu.json")],
                                cwd=root, capture_output=True, text=True, timeout=120)
        (output / "adaptive-cpu.txt").write_text(result.stdout + result.stderr)
        adaptive_file = output / 'adaptive-cpu.json'
        adaptive = json.loads(adaptive_file.read_text()) if adaptive_file.is_file() else {}
        pending = adaptive.get('pending_verification', [])
        cpu_checks = set(adaptive.get('checks', []))
        gpu_only = (result.returncode == 3 and adaptive.get('status') == 'pending_verification'
                    and {'graph-padded cost table', 'measured-cost budget selection'} <= cpu_checks
                    and pending and all(item.get('reason') == 'triton_launcher_requires_gpu' for item in pending))
        checks["upstream_adaptive_cpu_math"] = result.returncode == 0 or bool(gpu_only)
        result = subprocess.run([args.test_python, str(root / "tools/validate_cache_cpu.py"),
                                 "--upstream", args.upstream, "--output", str(output / "cache-cpu.json")],
                                cwd=root, capture_output=True, text=True, timeout=30)
        (output / "cache-cpu.txt").write_text(result.stdout + result.stderr)
        checks["upstream_cache_handlers_cpu"] = result.returncode == 0
    versions = {p: importlib.metadata.version(p) for p in ("ruff", "bandit")}
    report = {"schema": 2, "python": sys.version, "tools": versions, "checks": checks, "source_contract": contracts,
              "upstream_archives": archives,
              "test_summary": json.loads((output / "tests-summary.json").read_text()) if (output / "tests-summary.json").exists() else None,
              "upstream_contract_status": "checked" if contracts else "not_requested",
              "security_review": "Read audit.md alongside raw bandit.json; scanner findings require manual disposition",
              "gpu_execution": "not_performed", "model_quality": "not_evaluated"}
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    if any(value is False for value in checks.values()) or checks.get("bandit_high_findings"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
