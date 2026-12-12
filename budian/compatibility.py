"""Conservative OpenAI/vLLM request normalization; never change engine isolation.

Only representations with equivalent meanings are rewritten. Unknown optional
fields are ignored in compatible mode; malformed essential data still errors.
"""
import copy
import hashlib
import json

ENGINE_FIELDS = {"cache_salt", "kv_transfer_params", "ec_transfer_params", "priority", "request_id",
                 "chat_template", "mm_processor_kwargs", "vllm_xargs"}
FIELDS = {"model", "messages", "prompt", "stream", "stream_options", "temperature", "top_p", "max_tokens",
          "max_completion_tokens", "stop", "seed", "presence_penalty", "frequency_penalty", "tools", "tool_choice",
          "parallel_tool_calls", "response_format", "logprobs", "top_logprobs", "n", "best_of", "logit_bias",
          "top_k", "min_p", "repetition_penalty", "min_tokens", "ignore_eos", "skip_special_tokens",
          "spaces_between_special_tokens", "stop_token_ids", "include_stop_str_in_output", "structured_outputs"}


def function_spec(value):
    if not isinstance(value, dict):
        raise ValueError("function definition must be an object")
    function = value.get("function", value)
    if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
        raise ValueError("function name is required")
    result = {k: v for k, v in function.items() if k in {"name", "description", "parameters", "strict"}}
    if result.get("parameters") is None:
        result["parameters"] = {"type": "object", "properties": {}}
    if not isinstance(result["parameters"], dict):
        raise ValueError("function parameters must be a JSON schema object")
    return {"type": "function", "function": result}


def normalize(body, path, mode="compatible"):
    if not isinstance(body, dict):
        raise ValueError("JSON object required")
    if set(body) & ENGINE_FIELDS:
        raise ValueError("engine isolation/routing fields are managed by the server")
    if mode == "strict":
        if set(body) - FIELDS:
            raise ValueError("unsupported request fields")
        return body, False
    original = body
    body = copy.deepcopy(body)
    if "extra_body" in body:
        extra = body.pop("extra_body") or {}
        if not isinstance(extra, dict) or set(extra) & ENGINE_FIELDS:
            raise ValueError("invalid extra_body or engine isolation override")
        for key, value in extra.items():
            body.setdefault(key, value)
    for key in list(body):
        if body[key] is None:
            body.pop(key)
    if "max_output_tokens" in body:
        body.setdefault("max_tokens", body.pop("max_output_tokens"))
    if "max_tokens" in body and "max_completion_tokens" in body:
        limits = (body["max_tokens"], body["max_completion_tokens"])
        if any(type(n) is not int or n < 1 for n in limits):
            raise ValueError("invalid output token limit")
        body["max_tokens"] = min(limits)
        del body["max_completion_tokens"]
    structured = body.get("structured_outputs", {})
    for source, target in (("guided_json", "json"), ("guided_regex", "regex"), ("guided_choice", "choice")):
        if source in body:
            if not isinstance(structured, dict):
                raise ValueError("structured_outputs must be an object")
            structured.setdefault(target, body.pop(source))
            body["structured_outputs"] = structured
    # vLLM V1 supports n, but the legacy best_of sampling parameter is not
    # implemented there. Keep requested output count and report normalization.
    body.pop("best_of", None)
    if "functions" in body:
        body.setdefault("tools", body.pop("functions"))
    if "function_call" in body:
        body.setdefault("tool_choice", body.pop("function_call"))
    if "tools" in body:
        if not isinstance(body["tools"], list):
            raise ValueError("tools must be an array")
        body["tools"] = [function_spec(value) for value in body["tools"]]
        if not body["tools"]:
            body.pop("tools")
            body.pop("tool_choice", None)
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        function = choice.get("function", choice)
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise ValueError("tool choice needs a function name")
        body["tool_choice"] = {"type": "function", "function": {"name": function["name"]}}
    if isinstance(body.get("stop"), list) and not body["stop"]:
        body.pop("stop")
    if "stream_options" in body:
        options = body["stream_options"]
        if not isinstance(options, dict) or not body.get("stream", False):
            body.pop("stream_options")
        else:
            body["stream_options"] = {k: v for k, v in options.items() if k in {"include_usage", "continuous_usage_stats"} and type(v) is bool}
    pending = {}
    messages = body.get("messages")
    if isinstance(messages, list):
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError("messages must contain objects")
            if "function_call" in message:
                message.setdefault("tool_calls", [{"type": "function", "function": message.pop("function_call")}])
            calls = message.get("tool_calls")
            if calls is not None:
                if not isinstance(calls, list):
                    raise ValueError("tool_calls must be an array")
                normalized = []
                for call_index, call in enumerate(calls):
                    function = function_spec(call)["function"]
                    raw = call.get("function", call)
                    arguments = raw.get("arguments", "{}")
                    if not isinstance(arguments, str):
                        arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                    call_id = call.get("id") or "call_" + hashlib.sha256(f"{index}:{call_index}:{function['name']}:{arguments}".encode()).hexdigest()[:24]
                    if not isinstance(call_id, str):
                        raise ValueError("tool call id must be a string")
                    normalized.append({"id": call_id, "type": "function", "function": {"name": function["name"], "arguments": arguments}})
                    pending[call_id] = function["name"]
                message["tool_calls"] = normalized
            if message.get("role") == "function":
                message["role"] = "tool"
            if message.get("role") == "tool":
                call_id = message.get("tool_call_id")
                if not call_id:
                    options = [i for i, name in pending.items() if not message.get("name") or name == message["name"]]
                    if len(options) != 1:
                        raise ValueError("ambiguous tool result: supply tool_call_id")
                    call_id = options[0]
                    message["tool_call_id"] = call_id
                pending.pop(call_id, None)
                if not isinstance(message.get("content"), (str, list)):
                    message["content"] = json.dumps(message.get("content"), ensure_ascii=False)
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("input_text", "output_text"):
                        part["type"] = "text"
                    elif isinstance(part, dict) and part.get("type") == "input_image":
                        part["type"] = "image_url"
                        if isinstance(part.get("image_url"), str):
                            part["image_url"] = {"url": part["image_url"]}
                        if 'detail' in part and isinstance(part.get('image_url'), dict):
                            detail = part.pop('detail')
                            if 'detail' in part['image_url'] and part['image_url']['detail'] != detail:
                                raise ValueError('conflicting image detail settings')
                            part['image_url']['detail'] = detail
                    elif isinstance(part, dict) and part.get("type") == "video_url":
                        # The canonical form is {"type":"video_url","video_url":{"url":...}}.
                        if isinstance(part.get("video_url"), str):
                            part["video_url"] = {"url": part["video_url"]}
            for key in list(message):
                if key not in {"role", "content", "name", "tool_calls", "tool_call_id", "reasoning", "reasoning_content"}:
                    message.pop(key)
    body = {k: v for k, v in body.items() if k in FIELDS}
    return body, body != original
