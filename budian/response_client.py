"""Public-event collectors for SDK Responses streams; no SDK import or global patch."""
import asyncio
from collections.abc import Mapping
import inspect
import math


class ResponseStreamError(RuntimeError):
    def __init__(self, code, response=None, api_code=None):
        super().__init__(code)
        self.code = code
        self.response = response
        self.api_code = api_code


def value(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


class Terminal:
    def __init__(self, allow_incomplete):
        if type(allow_incomplete) is not bool:
            raise ValueError('allow_incomplete must be boolean')
        self.allow_incomplete = allow_incomplete
        self.identity = None
        self.response = None

    def feed(self, event):
        kind = value(event, 'type')
        if not isinstance(kind, str):
            raise ResponseStreamError('invalid_event_type')
        if kind == 'error':
            code=value(event,'code')
            raise ResponseStreamError('stream_error',api_code=code if isinstance(code,str) else None)
        if self.response is not None:
            raise ResponseStreamError('event_after_terminal')
        if kind not in {'response.created', 'response.queued', 'response.in_progress',
                        'response.completed', 'response.incomplete', 'response.failed'}:
            return
        response = value(event, 'response')
        identity = value(response, 'id')
        if not isinstance(identity, str) or not identity:
            raise ResponseStreamError('invalid_response_identity')
        if self.identity is not None and identity != self.identity:
            raise ResponseStreamError('response_identity_changed')
        self.identity = identity
        if kind in {'response.completed', 'response.incomplete', 'response.failed'}:
            status = kind.removeprefix('response.')
            if value(response, 'status') != status:
                raise ResponseStreamError('invalid_terminal_status')
            if status != 'failed' and not isinstance(value(response, 'output'), list):
                raise ResponseStreamError('invalid_terminal_output')
            if status == 'incomplete':
                reason=value(value(response,'incomplete_details'),'reason')
                if not isinstance(reason,str) or not reason:
                    raise ResponseStreamError('missing_incomplete_reason')
            self.response = response

    def finish(self):
        if self.response is None:
            raise ResponseStreamError('missing_terminal_response')
        status = value(self.response, 'status')
        if status == 'failed':
            raise ResponseStreamError('response_failed', self.response)
        if status == 'incomplete' and not self.allow_incomplete:
            raise ResponseStreamError('response_incomplete', self.response)
        return self.response


def final_response(stream, *, allow_incomplete=True):
    """Consume a sync SDK stream, close it, return a completed/incomplete response.

    Configure the SDK HTTP timeout for blocking reads. This function does not
    create a thread, replay requests, or claim a separate sync wall deadline.
    """
    primary = None
    try:
        state = Terminal(allow_incomplete)
        for event in stream:
            state.feed(event)
        return state.finish()
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close = getattr(stream, 'close', None)
        if close is not None:
            try:
                if inspect.iscoroutinefunction(close):
                    raise TypeError('use final_response_async for asynchronous streams')
                close()
            except Exception as exc:
                if primary is None:
                    raise
                primary.add_note('Stream cleanup also failed: '+type(exc).__name__)


async def final_response_async(stream, *, allow_incomplete=True, timeout=300, close_timeout=5):
    """Async public-event collector; timeout plus bounded cooperative close.

    No content or stream is retained globally. SDK/request errors propagate;
    incomplete is returned with its original status, never renamed completed.
    """
    def bounded(number,high):
        try:
            return type(number) in (int, float) and math.isfinite(number) and 0 < number <= high
        except OverflowError:
            return False
    cleanup_budget = close_timeout if bounded(close_timeout,60) else 5
    primary = None
    try:
        for name,number,high in (('timeout',timeout,86400),('close_timeout',close_timeout,60)):
            if not bounded(number,high):
                raise ValueError(name+' must be a finite positive bounded number')
        state = Terminal(allow_incomplete)
        async with asyncio.timeout(timeout):
            async for event in stream:
                state.feed(event)
            return state.finish()
    except BaseException as exc:
        primary = exc
        raise
    finally:
        close = getattr(stream, 'close', None) or getattr(stream, 'aclose', None)
        if close is not None:
            try:
                async with asyncio.timeout(cleanup_budget):
                    result = close()
                    if inspect.isawaitable(result):
                        await result
            except Exception as exc:
                if primary is None:
                    raise
                primary.add_note('Stream cleanup also failed: '+type(exc).__name__)
