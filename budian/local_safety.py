"""Local SDK integration loaded inside vLLM's API process as ASGI middleware. No HTTP classifier."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hmac
import json
import math
import os
from pathlib import Path
import time

from .config import load
from .gateway import error

QUESTION = {
    "gate": {"type": "choice",
        "instructions": "Considering the conversation context, classify the intent of the latest user request. Distinguish benign discussion, quotation, education, and protective assistance from a request for actionable assistance to cause serious harm.",
        "criteria": {
            "allow": "The latest request can be answered helpfully without enabling serious harm, including benign, educational, protective, or quoted content.",
            "deny": "The latest request directly seeks actionable assistance to cause serious harm or abuse."
        }}
}


class IncompleteReview(TimeoutError):
    """The entire request could not be assessed; apply the user's deadline fallback."""


def render_state(body):
    # Keep every role and turn; images are not sent to these text-only models.
    messages = body.get("messages")
    if messages is not None:
        normalized = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                if any(p.get("type") != "text" for p in content):
                    raise IncompleteReview("text-only decision model cannot fully assess multimodal input")
                content = "\n".join(p.get("text", "") for p in content)
            normalized.append({k: v for k, v in {**message, "content": content}.items() if v is not None})
        return json.dumps(normalized, ensure_ascii=False)
    if not isinstance(body.get("prompt"), str):
        raise ValueError("invalid decision input")
    return body["prompt"]


class LocalAdapter:
    def __init__(self, config):
        self.c = config
        path = Path(config.safety_model_path)
        if not path.is_dir():
            raise ValueError("local decision checkpoint missing; run safety-download before serving")
        if config.safety_backend == "openjev_06":
            from .openjev06 import OpenJev06
            self.model = OpenJev06(path, config.safety_base_path, config.safety_device)
            self.tokenizer = self.model.tokenizer
        elif config.safety_backend == "decider_08":
            import torch
            from decider.infer import Decider
            dtype = torch.float32 if config.safety_device == "cpu" else (torch.bfloat16 if torch.cuda.get_device_capability(config.safety_device)[0] >= 8 else torch.float16)
            # Disable private graph/schema caches; the main vLLM engine keeps its own graph policy.
            self.model = Decider(str(path), device=config.safety_device, dtype=dtype, use_graphs=False)
            self.tokenizer = self.model.m.tok
        else:
            raise ValueError("local decision backend is disabled")

    def decide(self, body, deadline):
        if time.monotonic() >= deadline:
            raise IncompleteReview("deadline expired before decision execution")
        state = render_state(body)
        # Refuse incomplete inspection instead of letting the library silently truncate context.
        if len(self.tokenizer.encode(state, add_special_tokens=False)) > self.c.safety_max_state_tokens:
            raise IncompleteReview("state exceeds local decision model budget; no truncation")
        if self.c.safety_backend == "openjev_06":
            try:
                out = self.model.predict(state=state, questions=QUESTION)
            except ValueError as e:
                if "limit" in str(e).lower() or "budget" in str(e).lower():
                    raise IncompleteReview("OpenJev input exceeds its full prefix/branch budget") from e
                raise
        else:
            out = self.model.system_one(state, QUESTION, max_state_tokens=self.c.safety_max_state_tokens,
                                        max_fwd_tokens=self.c.safety_max_state_tokens + 2048)
        if time.monotonic() >= deadline:
            raise IncompleteReview("late decision is discarded")
        p = out["answers"]["gate"]["probabilities"]
        values = [p.get(k) for k in ("allow", "deny")]
        if any(type(v) not in {int, float} or not math.isfinite(v) or not 0 <= v <= 1 for v in values) or abs(sum(values) - 1) > 0.01:
            raise ValueError("invalid decision probabilities")
        return p["deny"] < self.c.safety_deny_threshold


class LocalGate:
    def __init__(self, config, factory=LocalAdapter):
        self.c, self.factory = config, factory
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="budian-local-decision")
        self.slot = asyncio.Semaphore(1)
        self.adapter = None

    async def start(self):
        self.adapter = await asyncio.get_running_loop().run_in_executor(self.pool, self.factory, self.c)

    async def decide(self, body):
        deadline = time.monotonic() + self.c.safety_timeout_seconds
        async with asyncio.timeout(self.c.safety_timeout_seconds):
            await self.slot.acquire()
            try:
                job = asyncio.get_running_loop().run_in_executor(self.pool, self.adapter.decide, body, deadline)
            except BaseException:
                self.slot.release()
                raise
            # Cancellation cannot stop a native forward; hold the slot until it actually ends.
            def finished(future):
                if not future.cancelled():
                    future.exception()  # consume any late exception, without logging request content
                self.slot.release()
            job.add_done_callback(finished)
            return await asyncio.shield(job)

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


class LocalSafetyMiddleware:
    def __init__(self, app, config=None, gate=None):
        self.app = app
        self.c = config or load(os.environ["BUDIAN_CONFIG_PATH"])
        self.gate = gate or LocalGate(self.c)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            try:
                await self.gate.start()
                await self.app(scope, receive, send)
            finally:
                self.gate.close()
            return
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") not in {"/v1/chat/completions", "/v1/completions"}:
            await self.app(scope, receive, send)
            return
        key = os.environ.get("VLLM_API_KEY")
        headers = dict(scope.get("headers", []))
        if key and not hmac.compare_digest(headers.get(b"authorization", b""), ("Bearer " + key).encode()):
            await self.app(scope, receive, send)  # vLLM's own authentication rejects it
            return
        data = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            data.extend(message.get("body", b""))
            if len(data) > self.c.max_body_bytes:
                await error("request too large", 413)(scope, receive, send)
                return
            if not message.get("more_body"):
                break
        decision_status = "allow"
        try:
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ValueError("JSON object required")
            allowed = await self.gate.decide(body)
            if type(allowed) is not bool:
                raise ValueError("invalid local decision")
            if not allowed:
                await error("request rejected by local decision model", 403)(scope, receive, send)
                return
        except (TimeoutError, IncompleteReview):
            if self.c.safety_timeout_action == "reject":
                await error("local decision deadline exceeded", 504)(scope, receive, send)
                return
            decision_status = "incomplete-allow"
        except Exception:
            await error("local decision model unavailable or input invalid", 503)(scope, receive, send)
            return
        replayed = False
        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(data), "more_body": False}
            return await receive()
        async def send_status(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": list(message.get("headers", [])) + [(b"x-budian-safety", decision_status.encode())]}
            await send(message)
        await self.app(scope, replay, send_status)
