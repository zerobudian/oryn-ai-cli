"""Concurrent load generator for the RTX 5090 acceptance matrix.

Streams chat completions, measures TTFT and token rates, and classifies
429/errors so capacity limits are recorded instead of hidden.
"""
import argparse
import asyncio
import json
import math
import os
import sys
import time

import httpx

UNIT = 'The quick brown fox jumps over the lazy dog. '


def prompt_for(tokens):
    """Build roughly `tokens` English tokens (~4 chars/token)."""
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError('tokens must be a positive integer')
    target = tokens * 4
    return (UNIT * (target // len(UNIT) + 1))[:target]


def exact_prompt(tokenizer, tokens):
    """Build text whose re-encoded length equals `tokens` when possible."""
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError('tokens must be a positive integer')
    unit = tokenizer.encode(UNIT, add_special_tokens=False)
    if not unit:
        raise ValueError('tokenizer produced no tokens for the filler text')
    ids = (unit * (tokens // len(unit) + 1))[:tokens]
    text = tokenizer.decode(ids, skip_special_tokens=True)
    for _ in range(8):
        current = tokenizer.encode(text, add_special_tokens=False)
        if len(current) == tokens:
            return text
        delta = tokens - len(current)
        ids = current + unit[:delta] if delta > 0 else current[:tokens]
        if not ids:
            break
        text = tokenizer.decode(ids, skip_special_tokens=True)
    raise ValueError('tokenizer cannot produce an exact fill for the requested length')


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def summarize(records):
    ok = [row for row in records if row['status'] == 200]
    ttfts = [row['ttft'] for row in ok if row.get('ttft') is not None]
    statuses = {}
    for row in records:
        statuses[str(row['status'])] = statuses.get(str(row['status']), 0) + 1
    total_completion = sum(row.get('completion_tokens') or 0 for row in ok)
    total_prompt = sum(row.get('prompt_tokens') or 0 for row in ok)
    wall = max((row['ended'] - row['started'] for row in ok), default=0)
    finishes = {}
    for row in ok:
        reason = row.get('finish_reason') or 'unknown'
        finishes[reason] = finishes.get(reason, 0) + 1
    return {
        'requests': len(records), 'ok': len(ok), 'statuses': statuses,
        'ttft_p50_seconds': percentile(ttfts, .5), 'ttft_p99_seconds': percentile(ttfts, .99),
        'completion_tokens': total_completion, 'prompt_tokens': total_prompt,
        'wall_seconds': wall,
        'output_tokens_per_second': total_completion / wall if wall else None,
        'total_tokens_per_second': (total_completion + total_prompt) / wall if wall else None,
        'finish_reasons': finishes,
        'errors': [row.get('error') for row in records if row['status'] != 200][:5],
    }


async def one(client, body, headers, started_wall, timeout=None):
    started = time.perf_counter()
    ttft = None
    usage = None
    finish_reason = None
    try:
        async with client.stream('POST', '/v1/chat/completions', json=body, headers=headers) as response:
            if response.status_code != 200:
                text = (await response.aread()).decode('utf-8', 'replace')[:300]
                return {'status': response.status_code, 'started': started - started_wall,
                        'ended': time.perf_counter() - started_wall, 'error': text}
            async for line in response.aiter_lines():
                if timeout is not None and time.perf_counter() - started > timeout:
                    return {'status': -2, 'started': started - started_wall,
                            'ended': time.perf_counter() - started_wall, 'error': 'client_timeout'}
                if not line.startswith('data: '):
                    continue
                payload = line[6:].strip()
                if payload == '[DONE]':
                    break
                try:
                    event = json.loads(payload)
                except ValueError:
                    continue
                if event.get('usage'):
                    usage = event['usage']
                choices = event.get('choices') or []
                if choices:
                    if choices[0].get('finish_reason'):
                        finish_reason = choices[0]['finish_reason']
                    if choices[0].get('delta', {}).get('content') and ttft is None:
                        ttft = time.perf_counter() - started
        ended = time.perf_counter() - started_wall
        return {'status': 200, 'ttft': ttft, 'started': started - started_wall, 'ended': ended,
                'prompt_tokens': (usage or {}).get('prompt_tokens'),
                'completion_tokens': (usage or {}).get('completion_tokens'),
                'finish_reason': finish_reason}
    except Exception as exc:  # transport failures are recorded, not retried here
        return {'status': -1, 'started': started - started_wall,
                'ended': time.perf_counter() - started_wall, 'error': type(exc).__name__}


async def run(args):
    key = os.environ.get(args.key_env)
    if not key:
        raise SystemExit(f'missing {args.key_env}')
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=True)
        prompt, prompt_mode = exact_prompt(tokenizer, args.input_tokens), 'exact'
    else:
        prompt, prompt_mode = prompt_for(args.input_tokens), 'chars'
    sem = asyncio.Semaphore(args.concurrency)
    results = []
    limits = httpx.Limits(max_connections=args.concurrency + 4, max_keepalive_connections=args.concurrency + 4)
    async with httpx.AsyncClient(base_url=args.base, timeout=None, limits=limits) as client:
        async def worker(index):
            async with sem:
                session = args.session if args.session else f'load-{args.run_id}-{index}'
                content = prompt if prompt_mode == 'exact' else prompt + f'\nRequest {index}. Reply briefly.'
                body = {'messages': [{'role': 'user', 'content': content}],
                        'max_tokens': args.output_tokens, 'temperature': 0, 'seed': 0,
                        'stream': True, 'stream_options': {'include_usage': True}}
                headers = {'Authorization': f'Bearer {key}', 'X-Budian-Session': session}
                try:
                    call = one(client, body, headers, started_wall, args.timeout)
                    return await (asyncio.wait_for(call, args.timeout) if args.timeout else call)
                except asyncio.TimeoutError:
                    return {'status': -2, 'started': 0, 'ended': args.timeout, 'error': 'client_timeout'}
        started_wall = time.perf_counter()
        tasks = [worker(index) for index in range(args.requests)]
        for coro in asyncio.as_completed(tasks):
            results.append(await coro)
    summary = summarize(results)
    summary.update({'input_tokens_target': args.input_tokens, 'output_tokens': args.output_tokens,
                    'concurrency': args.concurrency, 'session': args.session or 'unique',
                    'prompt_mode': prompt_mode})
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:6006')
    parser.add_argument('--key-env', default='BUDIAN_API_KEY')
    parser.add_argument('--input-tokens', type=int, default=65536)
    parser.add_argument('--output-tokens', type=int, default=2048)
    parser.add_argument('--concurrency', type=int, default=1)
    parser.add_argument('--requests', type=int, default=None, help='defaults to concurrency')
    parser.add_argument('--session', default=None, help='shared session; omit for unique sessions')
    parser.add_argument('--run-id', default=str(int(time.time())))
    parser.add_argument('--tokenizer', default=None, help='local tokenizer path; builds an exact-length prompt instead of a character estimate')
    parser.add_argument('--timeout', type=float, default=None, help='per-request client timeout in seconds')
    parser.add_argument('--output', default=None)
    args = parser.parse_args(argv)
    if args.requests is None:
        args.requests = args.concurrency
    summary = asyncio.run(run(args))
    encoded = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            handle.write(encoded + '\n')
    print(encoded)
    return 0 if summary['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
