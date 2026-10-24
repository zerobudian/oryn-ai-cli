"""Build the complete, unchanged upstream checkout; no platform or kernel deletion."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--target", choices=["cuda", "rocm", "cpu"], default="cuda")
    p.add_argument("--cuda-arch-list", default=None, help="optional explicit multi-arch list; absent leaves upstream behavior unchanged")
    p.add_argument("--output-dir", default="dist-vllm")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    root = Path(a.source).resolve()
    if not all((root / x).is_file() for x in ("CMakeLists.txt", "pyproject.toml", "LICENSE")):
        p.error("not a complete vLLM source checkout")
    updates = {"VLLM_TARGET_DEVICE": a.target, "VLLM_USE_PRECOMPILED": "0"}
    problems = []
    if a.cuda_arch_list:
        if a.target != "cuda" or not re.fullmatch(r"\d+\.\d+(?:[; ]\d+\.\d+)*", a.cuda_arch_list):
            p.error("use an explicit numeric multi-architecture list for CUDA only")
        updates["TORCH_CUDA_ARCH_LIST"] = a.cuda_arch_list
    if a.target == "cuda":
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            problems.append("nvcc unavailable; native CUDA build cannot run")
        elif a.cuda_arch_list:
            supported = subprocess.run([nvcc, "--list-gpu-arch"], capture_output=True, text=True, check=True).stdout
            for arch in re.split("[; ]", a.cuda_arch_list):
                if "compute_" + arch.replace(".", "") not in supported.split():
                    problems.append(f"compiler does not list compute_{arch.replace('.', '')}")
    try:
        import torch
        if a.target == "cuda" and not torch.version.cuda:
            problems.append("CUDA-enabled PyTorch development package required")
        if a.target == "rocm" and not torch.version.hip:
            problems.append("ROCm PyTorch development package required")
    except ImportError:
        problems.append("PyTorch development package missing")
    cmd = [sys.executable, "-m", "pip", "wheel", str(root), "--no-deps", "--no-build-isolation", "--wheel-dir", str(Path(a.output_dir).resolve())]
    report = {"source": str(root), "target": a.target, "command": cmd, "environment_updates": updates,
              "problems": problems, "executed": False,
              "note": "unset arch list preserves inherited/upstream targets; no guarantee one wheel spans CUDA/ROCm/CPU or every CUDA architecture; upstream may fetch build dependencies"}
    if a.execute and not problems:
        result = subprocess.run(cmd, cwd=root, env=dict(os.environ, **updates))
        report.update(executed=True, returncode=result.returncode)
    print(json.dumps(report, indent=2))
    if a.execute and (problems or report.get("returncode")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
