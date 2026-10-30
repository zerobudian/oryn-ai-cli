"""Offline-corpus quality and paired-reference evaluation over OpenAI APIs.

Reports retain hashes and scores, never prompt/generated text. Expectations are
supplied by the corpus author; this tool does not invent quality pass thresholds.
"""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import httpx

from .model import digest


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def score_text(text, expectation):
    if not isinstance(text, str) or not isinstance(expectation, dict) or not expectation:
        raise ValueError("text and explicit expectation required")
    allowed = {"exact", "contains_all", "contains_none"}
    if set(expectation) - allowed:
        raise ValueError("unsupported scoring rule")
    results = []
    if "exact" in expectation:
        if not isinstance(expectation["exact"], str):
            raise ValueError("exact must be a string")
        results.append(text.strip() == expectation["exact"].strip())
    for key, invert in (("contains_all", False), ("contains_none", True)):
        if key in expectation:
            values = expectation[key]
            if not isinstance(values, list) or not values or any(not isinstance(s, str) or not s for s in values):
                raise ValueError("contains rules require nonempty string arrays")
            results.extend((s not in text) if invert else (s in text) for s in values)
    return sum(results) / len(results)


async def evaluate_case(client, url, key, model, case, output_tokens):
    started = time.perf_counter()
    row = {"id": case["id"], "request_sha256": text_hash(json.dumps(case["messages"], ensure_ascii=False, sort_keys=True))}
    try:
        response = await client.post(url.rstrip("/") + "/v1/chat/completions",
                                     headers={"Authorization": "Bearer " + key},
                                     json={"model": model, "messages": case["messages"], "temperature": 0,
                                           "seed": 0, "max_tokens": output_tokens})
        response.raise_for_status()
        body = response.json()
        if (not isinstance(body, dict) or body.get("error") is not None or
                not isinstance(body.get("choices"), list) or len(body["choices"]) != 1 or
                not isinstance(body["choices"][0], dict) or
                not isinstance(body["choices"][0].get("message"), dict)):
            raise ValueError("invalid or failed upstream response")
        answer = body["choices"][0]["message"]["content"]
        score = score_text(answer, case["expectation"])
        usage = body["usage"]
        if not isinstance(usage, dict):
            raise ValueError("invalid token usage")
        if "input_tokens" in case and usage["prompt_tokens"] != case["input_tokens"]:
            raise ValueError("actual templated input tokens differ from corpus")
        if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ("prompt_tokens", "completion_tokens")):
            raise ValueError("invalid token usage")
        # Server extensions can contain arbitrary strings. Keep only the numeric
        # usage counters and known finish reasons in this content-free report.
        usage = {k: usage[k] for k in ("prompt_tokens", "completion_tokens")}
        reason = body["choices"][0].get("finish_reason")
        row.update(ok=True, score=score, output_sha256=text_hash(answer), usage=usage,
                   finish_reason=reason if isinstance(reason, str) and reason in {
                       "stop", "length", "tool_calls", "function_call", "content_filter"} else None)
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, RecursionError) as exc:
        row.update(ok=False, error_type=type(exc).__name__)
    return {**row, "elapsed_s": time.perf_counter() - started}


async def run(args):
    cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    seen = set()
    for case in cases:
        if (not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"]
                or case["id"] in seen or not isinstance(case.get("messages"), list) or not case["messages"]):
            raise ValueError("unique string case ids and messages required")
        if "input_tokens" in case and (type(case["input_tokens"]) is not int or case["input_tokens"] < 1):
            raise ValueError("input_tokens must be a positive integer")
        score_text("", case.get("expectation"))  # validate before sending any content
        seen.add(case["id"])
    if not cases or not 1 <= args.output_tokens <= 131072:
        raise ValueError("nonempty corpus and valid output limit required")
    results = {}
    async with httpx.AsyncClient(timeout=args.timeout, trust_env=False) as client:
        for label, url, env, model in (("candidate", args.url, args.api_key_env, args.model),
                                      ("reference", args.reference_url, args.reference_api_key_env, args.reference_model)):
            if url:
                results[label] = [await evaluate_case(client, url, os.environ[env], model, case, args.output_tokens) for case in cases]
    summary = {}
    for label, rows in results.items():
        valid = [r["score"] for r in rows if r["ok"]]
        summary[label] = {"cases": len(rows), "errors": len(rows) - len(valid),
                          "mean_score": statistics.mean(valid) if valid else None}
    if "reference" in results:
        pairs = [(a["score"], b["score"]) for a, b in zip(results["candidate"], results["reference"]) if a["ok"] and b["ok"]]
        summary["paired_mean_delta"] = statistics.mean(a - b for a, b in pairs) if pairs else None
        summary["paired_cases"] = len(pairs)
    value = {"schema": 1, "corpus_sha256": digest(args.cases), "summary": summary, "results": results,
             "acceptance": "not_automatically_decided", "note": "Literal corpus scoring; not a comprehensive quality or safety certification"}
    Path(args.output).write_text(json.dumps(value, indent=2))
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="budian")
    parser.add_argument("--api-key-env", default="BUDIAN_API_KEY")
    parser.add_argument("--reference-url")
    parser.add_argument("--reference-model", default="budian-reference")
    parser.add_argument("--reference-api-key-env", default="BUDIAN_REFERENCE_API_KEY")
    parser.add_argument("--output-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=3600)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    try:
        asyncio.run(run(args))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"evaluation failed: {type(exc).__name__}\n")


if __name__ == "__main__":
    main()
