"""Check or prepare a packed Qwen4 PLE checkpoint for the pinned vLLM loader.

This tool only edits ``config.json`` (with an atomic backup).  It does not read
or rewrite tensor payloads, and it cannot prove that an engine/kernel will load
the checkpoint.  Packed NVFP4 shard names still require the optional
``qwen4-ple-checkpoint-compat`` upstream patch and an engine rebuild.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.ple_prepare import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    report = prepare(args.checkpoint, apply=args.apply)
    content = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        Path(args.output).write_text(content)
    print(content, end="")
    if report["status"] == "refused":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
