import asyncio
import unittest

from budian.response_client import final_response, final_response_async, ResponseStreamError


def event(status='completed',identity='resp_fixture'):
    response={'id':identity,'status':status,'output':[], 'incomplete_details':{'reason':'max_output_tokens'} if status=='incomplete' else None}
    return {'type':'response.'+status,'response':response}


class SyncStream:
    def __init__(self,events,close_error=False):
        self.events=events
        self.closed=0
        self.close_error=close_error
    def __iter__(self):return iter(self.events)
    def close(self):
        self.closed+=1
        if self.close_error:raise OSError('synthetic close failure')


class ResponseClientTests(unittest.IsolatedAsyncioTestCase):
    def test_sync_terminals_preserve_original_status_and_close(self):
        for status in ('completed','incomplete'):
            stream=SyncStream([event(status)])
            result=final_response(stream)
            self.assertEqual(result['status'],status)
            self.assertEqual(stream.closed,1)
        stream=SyncStream([event('failed')])
        with self.assertRaises(ResponseStreamError) as raised:final_response(stream)
        self.assertEqual(raised.exception.code,'response_failed')
        self.assertEqual(raised.exception.response['status'],'failed')
        self.assertEqual(stream.closed,1)
        with self.assertRaises(ResponseStreamError) as raised:
            final_response(SyncStream([event('incomplete')]),allow_incomplete=False)
        self.assertEqual(raised.exception.code,'response_incomplete')
        invalid=SyncStream([])
        with self.assertRaises(ValueError):final_response(invalid,allow_incomplete='yes')
        self.assertEqual(invalid.closed,1)

    def test_missing_conflicting_and_post_terminal_events_are_not_success(self):
        for events,code in (([],'missing_terminal_response'),
            ([event(),{'type':'error','code':'504'}],'stream_error'),
            ([event(),event()],'event_after_terminal'),
            ([{'type':'response.created','response':{'id':'first'}},event(identity='second')],'response_identity_changed'),
            ([{'type':'response.completed','response':{'id':'x','status':'incomplete','output':[]}}],'invalid_terminal_status')):
            with self.subTest(code=code):
                stream=SyncStream(events)
                with self.assertRaises(ResponseStreamError) as raised:final_response(stream)
                self.assertEqual(raised.exception.code,code)
                if code=='stream_error':self.assertEqual(raised.exception.api_code,'504')
                self.assertEqual(stream.closed,1)

    def test_cleanup_failure_never_turns_failure_into_success(self):
        with self.assertRaises(OSError):final_response(SyncStream([event()],True))
        with self.assertRaises(ResponseStreamError) as raised:final_response(SyncStream([],True))
        self.assertIn('OSError',raised.exception.__notes__[0])

    async def test_async_timeout_cancel_and_close_deadline(self):
        entered=asyncio.Event()
        class Blocked:
            def __init__(self):self.closed=0
            async def __aiter__(self):
                entered.set()
                await asyncio.Event().wait()
                yield event()
            async def close(self):self.closed+=1
        stream=Blocked()
        with self.assertRaises(TimeoutError):await final_response_async(stream,timeout=.01)
        self.assertEqual(stream.closed,1)
        entered.clear();stream=Blocked();task=asyncio.create_task(final_response_async(stream))
        await entered.wait();task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertEqual(stream.closed,1)
        class SlowClose:
            async def __aiter__(self):yield event()
            async def close(self):await asyncio.Event().wait()
        with self.assertRaises(TimeoutError):await final_response_async(SlowClose(),close_timeout=.01)
        for value in (0,True,float('inf'),10**400):
            invalid=Blocked()
            with self.assertRaises(ValueError):await final_response_async(invalid,timeout=value)
            self.assertEqual(invalid.closed,1)
            invalid=Blocked()
            with self.assertRaises(ValueError):await final_response_async(invalid,close_timeout=value)
            self.assertEqual(invalid.closed,1)

    async def test_async_error_never_returns_partial_terminal(self):
        closed=[]
        async def chunks():
            try:
                yield event('incomplete')
                yield {'type':'error'}
            finally:closed.append(True)
        with self.assertRaises(ResponseStreamError):await final_response_async(chunks())
        self.assertEqual(closed,[True])
