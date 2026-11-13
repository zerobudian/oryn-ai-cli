"""Deterministic malformed-input exercise of the gateway; no model or network."""
import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budian.config import Config
from budian.gateway import create_app


async def validate(count, seed):
    rng = random.Random(seed)
    sentinel = 'oryn_zdr_request_secret_8e6d1f36'
    values = [None, [], {}, True, False, 0, -1, 10**400, 1e308, '', 'x', '\ud800',
              [None], {'type': []}, ['x']]
    fields = ['stream', 'n', 'temperature', 'top_p', 'tools', 'tool_choice', 'stream_options',
              'stop', 'seed', 'max_tokens', 'functions', 'extra_body', 'logit_bias']
    statuses = Counter()
    def backend(request):
        return httpx.Response(200, json={'choices': [{'message': {'content': 'x'}, 'finish_reason': 'stop'}],
                                        'usage': {'prompt_tokens': 1, 'completion_tokens': 1}})
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'BUDIAN_API_KEY': 'synthetic'}):
        app = create_app(Config(state_dir=directory), 'private', httpx.MockTransport(backend))
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url='http://test',
                headers={'Authorization': 'Bearer synthetic'}) as client:
            for i in range(count):
                route = ('/v1/chat/completions', '/v1/completions', '/v1/responses')[i % 3]
                body = {'input': sentinel} if route.endswith('responses') else (
                    {'prompt': sentinel} if route == '/v1/completions' else
                    {'messages': [{'role': 'user', 'content': sentinel}]})
                if i % 5 == 0 and 'messages' in body:
                    body['messages'][0][rng.choice(['role', 'content', 'tool_calls', 'tool_call_id'])] = rng.choice(values)
                else:
                    body[rng.choice(fields)] = rng.choice(values)
                response = await client.post(route, content=json.dumps(body).encode())
                if response.status_code not in {200, 400, 404}:
                    raise AssertionError(f'case {i}: unexpected status {response.status_code}')
                statuses[str(response.status_code)] += 1
            response = await client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'x'}]})
            if response.status_code != 200:
                raise AssertionError('capacity leaked after malformed requests')
        for file in Path(directory).iterdir():
            if file.name not in {'performance.jsonl', 'performance.jsonl.1'}:
                raise AssertionError('ZDR wrote an unexpected file')
            for line in file.read_text().splitlines():
                snapshot = json.loads(line)
                if sentinel in line or not isinstance(snapshot, dict) or 'counts' not in snapshot:
                    raise AssertionError('ZDR performance log contains request content or malformed data')
    return {'seed': seed, 'requests': count, 'statuses': dict(statuses), 'unhandled_exceptions': 0,
            'final_valid_request_passed': True, 'zdr_request_content_not_persisted': True,
            'scope': 'actual ASGI gateway with synthetic backend; bounded deterministic combinations, not exhaustive inputs or GPU execution'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--requests', type=int, default=1200)
    parser.add_argument('--seed', type=int, default=310)
    args = parser.parse_args()
    if args.requests < 3:
        parser.error('at least three requests are required')
    result = asyncio.run(validate(args.requests, args.seed))
    Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'requests': result['requests'], 'statuses': result['statuses']}))


if __name__ == '__main__':
    main()
