"""Stateless Responses API bridge over the same guarded Chat Completions path.

No response database, background jobs or previous_response_id lookup is used.
Full conversation input is required, so ZDR and the local decision gate apply.
"""
import json
import secrets
import time
from .compatibility import FIELDS, normalize

MAX_BRIDGE_BYTES = 8 * 1024 * 1024
RESPONSE_FIELDS = (FIELDS - {"messages", "prompt", "max_tokens", "max_completion_tokens", "response_format", "n", "best_of"}) | {
    "input", "instructions", "previous_response_id", "background", "text", "reasoning", "store", "include",
    "conversation", "truncation", "max_output_tokens", "metadata", "user", "service_tier", "safety_identifier",
    "prompt_cache_key", "prompt_cache_retention"}


def to_chat(body, mode="compatible"):
    if not isinstance(body, dict):
        raise ValueError("JSON object required")
    if mode == "strict" and set(body) - RESPONSE_FIELDS:
        raise ValueError("unsupported Responses request fields")
    if body.get("previous_response_id") or body.get("background"):
        raise ValueError("stateless Responses requires full input and background=false")
    if body.get('include') or body.get('logprobs') or body.get('top_logprobs'):
        raise ValueError('Responses enrichment/logprobs are unavailable; use Chat for backend logprobs')
    messages = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    source = body.get("input")
    if isinstance(source, str):
        messages.append({"role": "user", "content": source})
    elif isinstance(source, list):
        for item in source:
            if not isinstance(item, dict):
                raise ValueError("Responses input items must be objects")
            kind = item.get("type", "message")
            if kind == "message":
                messages.append({"role": item.get("role", "user"), "content": item.get("content", "")})
            elif kind == "function_call":
                messages.append({"role": "assistant", "tool_calls": [{"type": "function", "id": item.get("call_id", item.get("id")),
                                  "function": {"name": item["name"], "arguments": item.get("arguments", "{}")}}]})
            elif kind == "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": item.get("output", "")})
            elif kind == "reasoning":
                # Provider reasoning signatures are transport metadata, not tool identities.
                continue
            else:
                raise ValueError("unsupported Responses input item")
    else:
        raise ValueError("Responses input must be text or an array")
    result = {k: v for k, v in body.items() if k not in {"input", "instructions", "previous_response_id", "background", "text", "reasoning", "store", "include", "conversation", "truncation"}}
    if body.get("conversation"):
        raise ValueError("server-side conversations are unavailable; provide full input")
    if isinstance(body.get("text"), dict) and isinstance(body["text"].get("format"), dict):
        format_spec = body["text"]["format"]
        if format_spec.get("type") == "json_schema":
            result["response_format"] = {"type": "json_schema", "json_schema": {k: v for k, v in format_spec.items() if k != "type"}}
        else:
            result["response_format"] = format_spec
    result["messages"] = messages
    if result.get("stream") is True:
        result["stream_options"] = {"include_usage": True}
    return normalize(result, "/v1/chat/completions")[0]


def usage(value):
    value = {} if value is None else value
    if not isinstance(value, dict) or any(value.get(key) is not None and not isinstance(value[key], dict)
                                          for key in ("prompt_tokens_details", "completion_tokens_details")):
        raise ValueError("invalid upstream usage")
    counts = [value.get(key, 0) for key in ("prompt_tokens", "completion_tokens", "total_tokens")]
    counts += [(value.get(parent) or {}).get(key, 0) for parent, key in (
        ("prompt_tokens_details", "cached_tokens"), ("prompt_tokens_details", "cache_write_tokens"), ("completion_tokens_details", "reasoning_tokens"))]
    if any(type(count) is not int or count < 0 for count in counts):
        raise ValueError("invalid upstream token counts")
    return {"input_tokens": value.get("prompt_tokens", 0), "output_tokens": value.get("completion_tokens", 0),
            "total_tokens": value.get("total_tokens", value.get("prompt_tokens", 0) + value.get("completion_tokens", 0)),
            "input_tokens_details": {key: (value.get("prompt_tokens_details") or {}).get(key, 0)
                                     for key in ("cached_tokens", "cache_write_tokens")},
            "output_tokens_details": {"reasoning_tokens": (value.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)}}


def finish_status(reason):
    if reason in ('length', 'content_filter'):
        return 'incomplete', 'max_output_tokens' if reason == 'length' else 'content_filter'
    if reason not in (None, 'stop', 'tool_calls', 'function_call'):
        raise ValueError('unsupported upstream finish reason')
    return 'completed', None


def envelope(model, output, token_usage=None, status="completed", response_id=None, request=None, incomplete_reason='max_output_tokens'):
    request = request or {}
    tools = [{"type": "function", **tool["function"]} for tool in request.get('tools', [])]
    choice = request.get('tool_choice', 'auto' if tools else 'none')
    if isinstance(choice, dict):
        choice = {"type": "function", "name": choice['function']['name']}
    return {"id": response_id or "resp_" + secrets.token_hex(16), "object": "response", "created_at": int(time.time()),
            "model": model, "status": status, "output": output, "error": None,
            "incomplete_details": {"reason": incomplete_reason} if status == "incomplete" else None,
            "usage": usage(token_usage), "store": False, "parallel_tool_calls": request.get('parallel_tool_calls', True),
            "tools": tools, "tool_choice": choice}


def from_chat(body, model, request=None):
    if (not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]
            or not isinstance(body["choices"][0], dict) or not isinstance(body["choices"][0].get("message"), dict)):
        raise ValueError("invalid upstream message")
    choice = body["choices"][0]
    message = choice["message"]
    status, reason = finish_status(choice.get('finish_reason'))
    output = []
    if message.get("content") is not None:
        if not isinstance(message["content"], str):
            raise ValueError("invalid upstream text")
        output.append({"type": "message", "id": "msg_" + secrets.token_hex(16), "role": "assistant", "status": status,
                       "content": [{"type": "output_text", "text": message["content"], "annotations": []}]})
    calls = message.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise ValueError("invalid upstream tool calls")
    for call in calls:
        if (not isinstance(call, dict) or not isinstance(call.get("function"), dict)
                or not isinstance(call.get("id"), str)
                or any(not isinstance(call["function"].get(key), str) for key in ("name", "arguments"))):
            raise ValueError("invalid upstream tool call")
        output.append({"type": "function_call", "id": "fc_" + secrets.token_hex(16), "call_id": call["id"],
                       "name": call["function"]["name"], "arguments": call["function"]["arguments"], "status": status})
    return envelope(body.get("model", model), output, body.get("usage"), status, request=request, incomplete_reason=reason)


async def sse_data(chunks, max_line_bytes=8 * 1024 * 1024):
    buffer = bytearray()
    async for chunk in chunks:
        chunk = chunk.encode() if isinstance(chunk, str) else chunk
        offset = 0
        while offset < len(chunk):
            boundary = chunk.find(b'\n', offset)
            end = len(chunk) if boundary < 0 else boundary
            if len(buffer) + end - offset > max_line_bytes:
                raise ValueError('upstream SSE line exceeds bounded parser capacity')
            buffer.extend(chunk[offset:end])
            if boundary < 0:
                break
            offset = boundary + 1
            if buffer.startswith(b"data:"):
                value = buffer[5:].strip()
                buffer.clear()
                if value == b"[DONE]":
                    return
                if value:
                    event = json.loads(value)
                    if not isinstance(event, dict):
                        raise ValueError("upstream SSE event must be an object")
                    yield event
            else:
                buffer.clear()
    if buffer.strip():
        raise ValueError("truncated upstream SSE event")
    raise ValueError("upstream SSE ended without terminator")


async def stream_from_chat(chunks, model, request=None, buffered=True):
    response = envelope(model, [], status="in_progress", request=request)
    sequence = 0
    def event(kind, **fields):
        nonlocal sequence
        value = {"type": kind, "sequence_number": sequence, **fields}
        sequence += 1
        return f"event: {kind}\ndata: {json.dumps(value, ensure_ascii=False)}\n\n".encode()
    yield event("response.created", response=response)
    yield event("response.in_progress", response=response)
    output, call_indices = [], {}
    text_fragments, argument_fragments = [], {}
    output_bytes = 0
    def reserve(text):
        nonlocal output_bytes
        if not isinstance(text, str):
            raise ValueError('upstream text fragments must be strings')
        output_bytes += len(text.encode())
        if output_bytes > MAX_BRIDGE_BYTES:
            raise ValueError('upstream output exceeds bounded bridge capacity')
    message_index = None
    tokens, finish = None, None
    try:
        async for value in sse_data(chunks):
            if "error" in value:
                failure = value['error']
                code = failure.get('code') if isinstance(failure, dict) else None
                code = str(code) if code in ('502', '503', '504', 502, 503, 504) else '502'
                yield event("error", message="upstream request timed out" if code == '504' else "upstream stream interrupted", code=code, param=None)
                return
            tokens = value.get("usage") or tokens
            for choice in value.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                if delta.get("content"):
                    if message_index is None:
                        message_index = len(output)
                        item = {"type": "message", "id": "msg_" + secrets.token_hex(16), "role": "assistant", "status": "in_progress", "content": []}
                        output.append(item)
                        yield event("response.output_item.added", output_index=message_index, item=item)
                        item["content"] = [{"type": "output_text", "text": "", "annotations": []}]
                        yield event("response.content_part.added", output_index=message_index, item_id=item["id"], content_index=0, part=item["content"][0])
                    item = output[message_index]
                    reserve(delta['content'])
                    if buffered:
                        text_fragments.append(delta['content'])
                    else:
                        item['content'][0]['text'] += delta['content']
                    yield event("response.output_text.delta", output_index=message_index, item_id=item["id"], content_index=0, delta=delta["content"], logprobs=[])
                for call in delta.get("tool_calls") or []:
                    index = call.get("index", 0)
                    function = call.get("function", {})
                    if index not in call_indices:
                        reserve(function.get('name', ''))
                        call_indices[index] = len(output)
                        argument_fragments[index] = []
                        item = {"type": "function_call", "id": "fc_" + secrets.token_hex(16), "call_id": call.get("id") or "call_" + secrets.token_hex(12),
                                "name": function.get("name", ""), "arguments": "", "status": "in_progress"}
                        output.append(item)
                        yield event("response.output_item.added", output_index=call_indices[index], item=item)
                    else:
                        item = output[call_indices[index]]
                        reserve(function.get('name', ''))
                        item["name"] += function.get("name", "")
                    if function.get("arguments"):
                        reserve(function['arguments'])
                        if buffered:
                            argument_fragments[index].append(function['arguments'])
                        else:
                            item['arguments'] += function['arguments']
                        yield event("response.function_call_arguments.delta", output_index=call_indices[index], item_id=item["id"], delta=function["arguments"])
        if finish is None:
            raise ValueError("upstream ended without finish_reason")
        status, reason = finish_status(finish)
        if buffered and message_index is not None:
            output[message_index]['content'][0]['text'] = ''.join(text_fragments)
            text_fragments.clear()
        if buffered:
            for call_index, output_index in call_indices.items():
                output[output_index]['arguments'] = ''.join(argument_fragments[call_index])
                argument_fragments[call_index].clear()
        for index, item in enumerate(output):
            item["status"] = status
            if item["type"] == "message":
                yield event("response.output_text.done", output_index=index, item_id=item["id"], content_index=0, text=item["content"][0]["text"], logprobs=[])
                yield event("response.content_part.done", output_index=index, item_id=item["id"], content_index=0, part=item["content"][0])
            else:
                yield event("response.function_call_arguments.done", output_index=index, item_id=item["id"], arguments=item["arguments"], name=item["name"])
            yield event("response.output_item.done", output_index=index, item=item)
        response.update(output=output, usage=usage(tokens), status=status,
                        incomplete_details={"reason": reason} if reason else None)
        yield event("response.incomplete" if status == 'incomplete' else "response.completed", response=response)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        yield event("error", message="invalid upstream event", code="502", param=None)
    finally:
        close = getattr(chunks, 'aclose', None)
        if close is not None:
            await close()
