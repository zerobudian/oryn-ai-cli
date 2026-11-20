"""Anthropic Messages translation over Oryn's existing chat generation path."""

import json
import secrets

from .responses import MAX_BRIDGE_BYTES, sse_data, usage

MESSAGES_PATH = '/v1/messages'
COUNT_TOKENS_PATH = MESSAGES_PATH + '/count_tokens'
ANTHROPIC_PATHS = {MESSAGES_PATH, COUNT_TOKENS_PATH}
FIELDS = {
    'model', 'messages', 'system', 'max_tokens', 'stream', 'stop_sequences',
    'temperature', 'top_p', 'top_k', 'tools', 'tool_choice', 'metadata',
}


def error_body(status, message):
    types = {400: 'invalid_request_error', 401: 'authentication_error',
             403: 'permission_error', 404: 'not_found_error',
             413: 'request_too_large', 429: 'rate_limit_error',
             503: 'overloaded_error', 529: 'overloaded_error'}
    return {'type': 'error', 'error': {'type': types.get(status, 'api_error'), 'message': message}}


def text_blocks(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(block, dict) and block.get('type') == 'text' and
        isinstance(block.get('text'), str) and not block.get('citations')
        for block in content
    ):
        return '\n'.join(block['text'] for block in content)
    raise ValueError('expected text content')


def convert_message(message):
    role, content = message['role'], message['content']
    if role not in ('user', 'assistant'):
        raise ValueError('Messages supports user and assistant roles')
    if isinstance(content, str):
        return [{'role': role, 'content': content}]
    if not isinstance(content, list) or not content:
        raise ValueError('message content must be text or a nonempty array')
    converted, parts, calls = [], [], []

    def flush():
        if parts or calls:
            row = {'role': role, 'content': parts.copy() if parts else None}
            if calls:
                row['tool_calls'] = calls.copy()
            converted.append(row)
            parts.clear()
            calls.clear()

    for block in content:
        kind = block['type']
        if kind == 'text':
            if calls:
                flush()
            parts.append({'type': 'text', 'text': text_blocks([block])})
        elif role == 'user' and kind == 'image':
            source = block['source']
            media = source['media_type']
            data = source['data']
            if source['type'] != 'base64' or media not in ('image/jpeg', 'image/png', 'image/webp') or not isinstance(data, str):
                raise ValueError('use inline Base64 JPEG, PNG or WebP for images')
            parts.append({'type': 'image_url', 'image_url': {'url': f'data:{media};base64,{data}'}})
        elif role == 'assistant' and kind == 'tool_use':
            if not isinstance(block['input'], dict) or not all(
                isinstance(block[key], str) and block[key] for key in ('id', 'name')
            ):
                raise ValueError('tool_use requires an id, name and object input')
            calls.append({'id': block['id'], 'type': 'function',
                          'function': {'name': block['name'], 'arguments': json.dumps(block['input'], ensure_ascii=False)}})
        elif role == 'user' and kind == 'tool_result':
            if not isinstance(block['tool_use_id'], str) or not block['tool_use_id']:
                raise ValueError('tool_result requires a tool_use_id')
            flush()
            result = text_blocks(block.get('content', ''))
            if block.get('is_error') is True:
                result = 'Tool execution failed.\n' + result
            converted.append({'role': 'tool', 'tool_call_id': block['tool_use_id'], 'content': result})
        else:
            raise ValueError('unsupported Messages content block')
    flush()
    return converted


def to_chat(body, *, count_only=False):
    if not isinstance(body, dict) or set(body) - FIELDS:
        raise ValueError('unsupported Messages fields')
    if type(body.get('stream', False)) is not bool or (count_only and body.get('stream')):
        raise ValueError('invalid Messages stream option')
    if not isinstance(body.get('model'), str) or not body['model']:
        raise ValueError('model is required')
    if not count_only and (type(body.get('max_tokens')) is not int or body['max_tokens'] < 1):
        raise ValueError('max_tokens must be a positive integer')
    if not isinstance(body.get('messages'), list) or not body['messages']:
        raise ValueError('messages must be a nonempty array')
    messages = []
    if 'system' in body:
        messages.append({'role': 'system', 'content': text_blocks(body['system'])})
    for message in body['messages']:
        messages.extend(convert_message(message))

    result = {key: body[key] for key in ('model', 'max_tokens', 'stream', 'temperature', 'top_p', 'top_k') if key in body}
    result['messages'] = messages
    if 'stop_sequences' in body:
        stops = body['stop_sequences']
        if not isinstance(stops, list) or any(not isinstance(stop, str) or not stop for stop in stops):
            raise ValueError('stop_sequences must contain nonempty strings')
        if stops:
            result['stop'] = stops
    if 'tools' in body:
        if not isinstance(body['tools'], list):
            raise ValueError('tools must be an array')
        tools = []
        for tool in body['tools']:
            if tool.get('type', 'custom') != 'custom' or not isinstance(tool['input_schema'], dict):
                raise ValueError('only custom tools with input_schema are supported')
            function = {'name': tool['name'], 'parameters': tool['input_schema']}
            if 'description' in tool:
                function['description'] = tool['description']
            if 'strict' in tool:
                function['strict'] = tool['strict']
            tools.append({'type': 'function', 'function': function})
        if tools:
            result['tools'] = tools
    if 'tool_choice' in body:
        choice = body['tool_choice']
        kind = choice['type']
        if kind == 'tool':
            if not isinstance(choice.get('name'), str) or not choice['name']:
                raise ValueError('tool_choice requires a tool name')
            result['tool_choice'] = {'type': 'function', 'function': {'name': choice['name']}}
        elif kind in ('auto', 'none', 'any'):
            result['tool_choice'] = 'required' if kind == 'any' else kind
        else:
            raise ValueError('unsupported tool_choice')
        if 'disable_parallel_tool_use' in choice:
            value = choice['disable_parallel_tool_use']
            if type(value) is not bool:
                raise ValueError('disable_parallel_tool_use must be boolean')
            result['parallel_tool_calls'] = not value
    if result.get('stream'):
        result['stream_options'] = {'include_usage': True}
    return result


def token_usage(value):
    result = usage(value)
    return {key: result[key] for key in ('input_tokens', 'output_tokens')}


def stop_fields(choice, stops):
    reason = choice['finish_reason']
    reason_map = {'stop': 'end_turn', 'length': 'max_tokens', 'tool_calls': 'tool_use',
                  'function_call': 'tool_use', 'content_filter': 'refusal'}
    if reason not in reason_map:
        raise ValueError('invalid upstream finish reason')
    stop = choice.get('stop_reason')
    if reason == 'stop' and isinstance(stop, str) and stop in stops:
        return {'stop_reason': 'stop_sequence', 'stop_sequence': stop}
    return {'stop_reason': reason_map[reason], 'stop_sequence': None}


def envelope(model, tokens=None):
    return {'id': 'msg_' + secrets.token_hex(16), 'type': 'message', 'role': 'assistant',
            'model': model, 'content': [], 'stop_reason': None, 'stop_sequence': None,
            'usage': token_usage(tokens)}


def tool_block(identifier, name, arguments):
    if not all(isinstance(value, str) and value for value in (identifier, name, arguments)):
        raise ValueError('invalid upstream tool call')
    inputs = json.loads(arguments)
    if not isinstance(inputs, dict):
        raise TypeError('upstream tool input must be an object')
    return {'type': 'tool_use', 'id': identifier, 'name': name, 'input': inputs}


def from_chat(body, model, stops):
    choice, = body['choices']
    message = choice['message']
    response = envelope(model, body.get('usage'))
    if message.get('content') is not None:
        if not isinstance(message['content'], str):
            raise ValueError('invalid upstream text')
        response['content'].append({'type': 'text', 'text': message['content']})
    for call in message.get('tool_calls') or []:
        function = call['function']
        response['content'].append(tool_block(call['id'], function['name'], function['arguments']))
    response.update(stop_fields(choice, stops))
    return response


def event(kind, **fields):
    return f'event: {kind}\ndata: {json.dumps({"type": kind, **fields})}\n\n'.encode()


async def stream_from_chat(chunks, model, stops):
    """Relay text live and serialize completed tool blocks in their index order."""
    calls, finish, tokens = {}, None, None
    buffered_bytes = 0
    text_started = False
    message_started = False
    response = envelope(model)
    try:
        async for item in sse_data(chunks):
            if 'error' in item:
                raise ValueError('upstream stream interrupted')
            if item.get('usage') is not None:
                tokens = token_usage(item['usage'])
            if not message_started:
                if tokens is not None:
                    response['usage']['input_tokens'] = tokens['input_tokens']
                yield event('message_start', message=response)
                message_started = True
            choices = item.get('choices', [])
            if not choices:
                continue
            choice, = choices
            if choice.get('finish_reason') is not None:
                finish = stop_fields(choice, stops)
            delta = choice.get('delta') or {}
            text = delta.get('content')
            if text:
                if not isinstance(text, str):
                    raise ValueError('invalid upstream text')
                if not text_started:
                    yield event('content_block_start', index=0, content_block={'type': 'text', 'text': ''})
                    text_started = True
                yield event('content_block_delta', index=0, delta={'type': 'text_delta', 'text': text})
            for call in delta.get('tool_calls') or []:
                index = call['index']
                if type(index) is not int or not 0 <= index < 1024:
                    raise ValueError('invalid upstream tool index')
                state = calls.setdefault(index, {'id': '', 'name': [], 'arguments': []})
                identifier = call.get('id')
                if identifier is not None:
                    if not isinstance(identifier, str) or (state['id'] and state['id'] != identifier):
                        raise ValueError('invalid upstream tool id')
                    if not state['id']:
                        state['id'] = identifier
                        buffered_bytes += len(identifier.encode())
                function = call.get('function') or {}
                for key in ('name', 'arguments'):
                    value = function.get(key)
                    if value is not None:
                        if not isinstance(value, str):
                            raise ValueError('invalid upstream tool delta')
                        if value:
                            buffered_bytes += len(value.encode())
                            state[key].append(value)
                if buffered_bytes > MAX_BRIDGE_BYTES:
                    raise ValueError('upstream tool output exceeds bridge capacity')
        if finish is None or not message_started:
            raise ValueError('upstream ended without finish_reason')
        if text_started:
            yield event('content_block_stop', index=0)
        for index, key in enumerate(sorted(calls), int(text_started)):
            call = calls[key]
            arguments = ''.join(call['arguments'])
            block = tool_block(call['id'], ''.join(call['name']), arguments)
            yield event('content_block_start', index=index, content_block={**block, 'input': {}})
            yield event('content_block_delta', index=index, delta={'type': 'input_json_delta', 'partial_json': arguments})
            yield event('content_block_stop', index=index)
        yield event('message_delta', delta=finish, usage=tokens or token_usage(None))
        yield event('message_stop')
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        data = error_body(502, 'Invalid or interrupted upstream event')
        yield event('error', error=data['error'])
    finally:
        close = getattr(chunks, 'aclose', None)
        if close is not None:
            await close()
