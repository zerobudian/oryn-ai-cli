"""Check by default; explicitly apply/revert a pinned optional upstream patch."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.upstream_patches import apply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--patch', choices=['mtp-sm120', 'av-cpu-costs', 'awq-sm89-chunked', 'awq-moe-channel',
                                            'session-kv-idle-wakeup', 'session-kv-ownership-events',
                                            'session-kv-pool-events', 'qwen4-ple-checkpoint-compat'],
                        default='mtp-sm120')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--apply', action='store_true')
    actions.add_argument('--revert', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    report = apply(args.source, 'apply' if args.apply else 'revert' if args.revert else 'check', args.patch)
    content = json.dumps(report, indent=2)+'\n'
    if args.output:
        Path(args.output).write_text(content)
    print(content, end='')


if __name__ == '__main__':
    main()
