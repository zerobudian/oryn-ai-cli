"""Re-check the software items documented as remaining in docs/vllm-upgrade-diff.md.

This is a read-only source/doc consistency check.  It does not import vLLM, run
CUDA, load weights, or certify any GPU behavior.  Missing files or symbols are
reported as failures so the documentation cannot silently claim landed work.
"""
import argparse
import json
import sys
from pathlib import Path

DOC = "docs/vllm-upgrade-diff.md"


def _read(root, relative):
    path = root / relative
    return path.read_text() if path.is_file() else None


def _check_item(root, item):
    problems = []
    for relative in item["files"]:
        text = _read(root, relative)
        if text is None:
            problems.append(f"missing file: {relative}")
            continue
        for needle in item.get("contains", ()):
            if needle not in text:
                problems.append(f"{relative}: missing {needle!r}")
        for needle in item.get("excludes", ()):
            if needle in text:
                problems.append(f"{relative}: unexpected {needle!r}")
    doc = _read(root, item.get("doc", DOC))
    if doc is None:
        problems.append(f"missing doc: {item.get('doc', DOC)}")
    else:
        for needle in item.get("doc_contains", ()):
            if needle not in doc:
                problems.append(f"{item.get('doc', DOC)}: missing {needle!r}")
    return {"item": item["name"], "ok": not problems, "problems": problems}


ITEMS = (
    {
        "name": "1 rtx_kernels removed gfx942 attribute",
        "files": ["budian/rtx_kernels.py"],
        "contains": ("INT4_GFX942_SYMBOL = \"is_k3_situ_int4_gfx942\"",
                     "def int4_gfx942_state", "getattr(method, \"is_k3_situ_aiter\", False)"),
        "excludes": ("method.is_k3_situ_int4_gfx942",),
        "doc_contains": ("### 5.1", "SM120/AITER 实机分支未运行"),
    },
    {
        "name": "2-3 session KV step protocol",
        "files": ["budian/session_kv_manager.py"],
        "contains": ("def commit_hits(self, keys, req_context):",
                     "def prepare_store(self, keys, req_context, *, trigger=None",
                     "def complete_store(self, keys, req_context, *, trigger=None",
                     "def on_step_end(self, context):"),
        "doc_contains": ("真实 offloading connector 下的调用序列", "真实会话命中计数"),
    },
    {
        "name": "4 max-model-len -1",
        "files": ["budian/runtime.py"],
        "contains": ("max_model_len = '-1' if config.auto_fit_context else str(config.max_model_len)",),
        "doc_contains": ("真实 Qwen4 显存 auto-fit 行为",),
    },
    {
        "name": "5 adaptive CPU validator",
        "files": ["tools/validate_adaptive_cpu.py"],
        "contains": ("def allocator_plan", "triton_launcher_requires_gpu"),
        "doc_contains": ("Triton kernel 的 GPU 数值/顺序",),
    },
    {
        "name": "6 audit source contracts",
        "files": ["tools/audit.py"],
        "contains": ("moe_quant_algo", "self.manager.commit_hits(",
                     "self.manager.on_step_end("),
        "doc_contains": ("24/24 PASS",),
    },
    {
        "name": "7 qwen4 engine_support registry gate",
        "files": ["budian/model_profile.py"],
        "contains": ("Qwen4MoeForConditionalGeneration", "qwen4_moe"),
        "doc_contains": ("⑦", "engine_support"),
    },
    {
        "name": "8 V2 runner env no longer admitted/emitted",
        "files": ["budian/speculation.py"],
        "contains": ("Model Runner V2 is now upstream's only runner",
                     "env.get(\"VLLM_USE_V2_MODEL_RUNNER\") == \"0\""),
        "excludes": ("\"VLLM_USE_V2_MODEL_RUNNER\":", "environment[\"VLLM_USE_V2_MODEL_RUNNER\"]"),
        "doc_contains": ("仅把显式 `0` 当作",),
    },
    {
        "name": "9 qwen4 KV dtype fallback",
        "files": ["budian/runtime.py"],
        "contains": ("qwen4_qsa_rejects_fp8_e5m2",),
        "doc_contains": ("QSA 实机 KV 布局与数值",),
    },
    {
        "name": "session KV software surfaces exist",
        "files": ["budian/session_kv_connector.py", "budian/session_kv_copy_observation.py",
                  "budian/session_kv_gpu.py", "budian/session_kv_cpu.py",
                  "upstream/patches/session-kv-ownership-events.patch",
                  "upstream/patches/session-kv-pool-events.patch",
                  "upstream/patches/session-kv-idle-wakeup.patch"],
        "contains": (),
        "doc_contains": ("enforce` 继续拒绝启动",),
        "doc": "docs/session-kv-wiring-gaps.md",
    },
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    results = [_check_item(root, item) for item in ITEMS]
    if args.json:
        print(json.dumps({"root": str(root), "results": results}, indent=2))
    else:
        for result in results:
            print(("PASS " if result["ok"] else "FAIL ") + result["item"])
            for problem in result["problems"]:
                print("  - " + problem)
        print(f"TOTAL {sum(r['ok'] for r in results)}/{len(results)}")
    return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
