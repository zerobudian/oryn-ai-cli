"""Real HTTP/SSE measurements. Input corpus and tokenizer counts must be supplied."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import statistics
import time

import httpx


async def sample_memory(stop, peaks):
    while not stop.is_set():
        try:
            p = await asyncio.create_subprocess_exec("nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits",
                                                     stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            try:
                output, _ = await asyncio.wait_for(p.communicate(), 3)
            except asyncio.TimeoutError:
                p.kill()
                await p.wait()
                return
            if p.returncode:
                return
            for row in output.decode().strip().splitlines():
                uuid, used = row.split(",")
                value = float(used.strip())
                if not uuid.strip() or not math.isfinite(value) or value < 0:
                    raise ValueError("invalid GPU memory sample")
                peaks[uuid.strip()] = max(peaks.get(uuid.strip(), 0), value)
        except (OSError, ValueError):
            return
        try:
            await asyncio.wait_for(stop.wait(), 0.5)
        except asyncio.TimeoutError:
            pass


def percentile(values, p):
    return sorted(values)[max(0, int(len(values) * p + 0.999999) - 1)] if values else None


async def measure(client, url, key, model, case, output_tokens):
    started = time.perf_counter()
    first = last = None
    usage = None
    completed = False
    finished = False
    try:
        async with client.stream("POST", url.rstrip("/") + "/v1/chat/completions",
                                 headers={"Authorization": f"Bearer {key}"},
                                 json={"model": model, "messages": case["messages"], "temperature": 0,
                                       "max_tokens": output_tokens, "stream": True,
                                       "stream_options": {"include_usage": True}}) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                if line[5:].strip() == "[DONE]":
                    completed = True
                    break
                event = json.loads(line[5:])
                if not isinstance(event, dict) or not isinstance(event.get("choices", []), list):
                    raise ValueError("invalid stream event")
                if "error" in event:
                    raise ValueError("stream contains backend error")
                now = time.perf_counter()
                for choice in event.get("choices", []):
                    if not isinstance(choice, dict) or not isinstance(choice.get("delta", {}), dict):
                        raise ValueError("invalid stream choice")
                    if choice.get("index", 0) != 0:
                        raise ValueError("unexpected output sequence")
                    if choice.get("finish_reason") is not None:
                        if choice["finish_reason"] not in {"stop", "length", "tool_calls", "function_call"}:
                            raise ValueError("unsuccessful stream finish")
                        finished = True
                    delta = choice.get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls"):
                        first = now if first is None else first
                        last = now
                if event.get("usage"):
                    usage = event["usage"]
        if not completed or not finished or not isinstance(usage, dict) or first is None:
            raise ValueError("missing stream terminator, usage or output chunks")
        if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ("prompt_tokens", "completion_tokens")) or usage["completion_tokens"] == 0:
            raise ValueError("invalid token usage")
        if usage["prompt_tokens"] != case["input_tokens"]:
            raise ValueError("actual prompt tokens differ from corpus tokenizer count")
        generated = usage["completion_tokens"]
        if generated > output_tokens:
            raise ValueError("output usage exceeds requested budget")
        return {"ok": True, "input_tokens": usage["prompt_tokens"], "output_tokens": generated,
                "ttft_s": first - started, "tpot_s": (last - first) / (generated - 1) if generated > 1 else None,
                "elapsed_s": time.perf_counter() - started}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, RecursionError) as e:
        return {"ok": False, "error_type": type(e).__name__}


async def run(args):
    cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    if not cases:
        raise ValueError("empty corpus")
    if any(not isinstance(case, dict) or type(case.get("input_tokens")) is not int or case["input_tokens"] < 1
           or not isinstance(case.get("messages"), list) or not case["messages"] for case in cases):
        raise ValueError("corpus requires nonempty messages and positive integer input_tokens")
    key = os.environ[args.api_key_env]
    results = []
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        for length in args.lengths:
            corpus = [x for x in cases if x["input_tokens"] == length]
            if not corpus:
                raise ValueError(f"no tokenizer-verified case for {length} prompt tokens")
            for concurrency in args.concurrency:
                warmups = [await measure(client, args.url, key, args.model, corpus[0], args.output_tokens)
                           for _ in range(args.warmup_requests)]
                async def slot(i):
                    rows = []
                    for j in range(args.requests_per_slot):
                        rows.append(await measure(client, args.url, key, args.model,
                                                  corpus[(i + j) % len(corpus)], args.output_tokens))
                    return rows
                started = time.perf_counter()
                peaks, stopped = {}, asyncio.Event()
                sampler = asyncio.create_task(sample_memory(stopped, peaks))
                try:
                    rows = [r for group in await asyncio.gather(*(slot(i) for i in range(concurrency))) for r in group]
                    elapsed = time.perf_counter() - started
                finally:
                    stopped.set()
                    await sampler
                passed = [r for r in rows if r["ok"]]
                inp = sum(r["input_tokens"] for r in passed)
                out = sum(r["output_tokens"] for r in passed)
                results.append({"prompt_tokens": length, "concurrency": concurrency,
                    "successful_requests": len(passed), "failed_requests": len(rows) - len(passed),
                    "wall_seconds": elapsed, "input_tokens_per_s": inp / elapsed,
                    "output_tokens_per_s": out / elapsed, "total_tokens_per_s": (inp + out) / elapsed,
                    "ttft_p50_s": statistics.median(r["ttft_s"] for r in passed) if passed else None,
                    "ttft_p95_s": percentile([r["ttft_s"] for r in passed], 0.95),
                    "tpot_p50_s": statistics.median([r["tpot_s"] for r in passed if r["tpot_s"] is not None]) if any(r["tpot_s"] is not None for r in passed) else None,
                    "gpu_memory_peak_sampled_mib": peaks or None, "warmup_requests": warmups,
                    "requests": rows})
    Path(args.output).write_text(json.dumps({"results": results,
        "limits": "HTTP TTFT includes transport; TPOT uses SSE chunk arrival and usage, not kernel token timestamps; VRAM is device-wide sampled every ~0.5s, may miss peaks/include other processes; no quality claim; corpus content is not copied to report"}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--api-key-env", default="BUDIAN_API_KEY")
    p.add_argument("--model", default="budian")
    p.add_argument("--cases", required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[32768, 65536, 98304, 130048])
    p.add_argument("--concurrency", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    p.add_argument("--requests-per-slot", type=int, default=2)
    p.add_argument("--warmup-requests", type=int, default=1)
    p.add_argument("--output-tokens", type=int, default=1024)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--output", default="benchmark.json")
    args = p.parse_args()
    if (args.requests_per_slot < 1 or args.output_tokens < 1 or args.warmup_requests < 0
            or any(x < 1 or x > 64 for x in args.concurrency) or any(x < 1 for x in args.lengths)
            or not math.isfinite(args.timeout) or args.timeout <= 0):
        p.error("invalid request/concurrency settings")
    try:
        asyncio.run(run(args))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(2, f"benchmark failed: {type(exc).__name__}\n")


if __name__ == "__main__":
    main()
