#!/usr/bin/env python3
"""Summarize actually launched CUDA kernels from an Nsight Systems export.

Example (on a GPU machine, with a representative prefill *and* decode):
    nsys profile --trace=cuda --sample=none -o run -- <engine command>
    nsys export --type=sqlite --output=run.sqlite run.nsys-rep
    python tools/gpu_trace_kernels.py run.sqlite --role 'moe=EXPRESSION' \
        --role 'qsa=EXPRESSION' --role 'ple=EXPRESSION' --output report.json

The caller chooses the role patterns from the installed engine and inspected
trace; a missing match is evidence of an incomplete observation, not proof
that an operation did not run. Kernel names and launch counts do not prove
operand precision: verify executed instructions and tensor types separately
with NVIDIA Nsight Compute / SASS and engine-specific evidence.
"""
import argparse
import json
import re
import sqlite3
from pathlib import Path


def collect(path, roles):
    """Read a read-only nsys SQLite export and match user-supplied role regexes."""
    path = Path(path).resolve(strict=True)
    patterns = {}
    for role, pattern in roles.items():
        if not role or not pattern:
            raise ValueError('role names and patterns must be nonempty')
        patterns[role] = re.compile(pattern, re.IGNORECASE)
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {'CUPTI_ACTIVITY_KIND_KERNEL', 'StringIds'} <= tables:
            raise ValueError('not an nsys CUDA kernel SQLite export')
        columns = {row[1] for row in db.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)')}
        string_columns = {row[1] for row in db.execute('PRAGMA table_info(StringIds)')}
        name_field = next((name for name in ('demangledName', 'shortName', 'mangledName')
                           if name in columns), None)
        if name_field is None or not {'start', 'end'} <= columns or not {'id', 'value'} <= string_columns:
            raise ValueError('unsupported nsys kernel or StringIds schema')
        # name_field comes exclusively from the constant allowlist above.
        rows = db.execute(
            f'SELECT s.value, COUNT(*), SUM(k.end-k.start) '
            f'FROM CUPTI_ACTIVITY_KIND_KERNEL AS k LEFT JOIN StringIds AS s ON s.id=k.{name_field} '
            'GROUP BY s.value ORDER BY SUM(k.end-k.start) DESC, s.value').fetchall()
    kernels = [{'name': name or '<unknown>', 'launches': int(count), 'duration_ns': int(duration or 0)}
               for name, count, duration in rows]
    matches = {role: {'pattern': roles[role],
                      'kernels': [entry for entry in kernels if pattern.search(entry['name'])]}
               for role, pattern in patterns.items()}
    return {
        'source': str(path), 'kernel_launches': sum(item['launches'] for item in kernels),
        'kernels': kernels, 'roles': matches,
        'interpretation': 'Kernel launches only; role labels are user-supplied, and arithmetic precision is not verified.',
        'precision_verified': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('trace', help='nsys SQLite export; opened read-only')
    parser.add_argument('--role', action='append', default=[], metavar='ROLE=REGEX',
                        help='match an observed kernel to a role; can be supplied multiple times')
    parser.add_argument('--output', help='optional JSON output path; stdout when omitted')
    args = parser.parse_args()
    roles = {}
    for item in args.role:
        name, separator, pattern = item.partition('=')
        if not separator or not name or not pattern or name in roles:
            parser.error('each --role must be a unique nonempty ROLE=REGEX')
        roles[name] = pattern
    try:
        result = collect(args.trace, roles)
    except (OSError, sqlite3.Error, ValueError, re.error) as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        if Path(args.output).resolve() == Path(args.trace).resolve():
            parser.error('output must not overwrite the source trace')
        Path(args.output).write_text(rendered, encoding='utf-8')
    else:
        print(rendered, end='')


if __name__ == '__main__':
    main()
