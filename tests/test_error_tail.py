import json
import tempfile
import unittest
from pathlib import Path

from budian.error_tail import ErrorTail, redact
from budian.worker import record_backend_error


class ErrorTailTests(unittest.TestCase):
    def test_only_lines_that_look_like_failures_are_kept(self):
        tail = ErrorTail(limit=3)
        self.assertFalse(tail.feed('INFO starting server'))
        self.assertFalse(tail.feed('request completed in 12ms'))
        self.assertTrue(tail.feed('ERROR engine core failed'))
        self.assertTrue(tail.feed('ValueError: bad configuration'))
        self.assertEqual(tail.last(), 'ValueError: bad configuration')
        self.assertEqual(len(tail.lines()), 2)

    def test_the_buffer_is_bounded_and_ordered(self):
        tail = ErrorTail(limit=2)
        for index in range(5):
            tail.feed(f'Error number {index}')
        self.assertEqual(tail.lines(), ['Error number 3', 'Error number 4'])
        self.assertEqual(len(tail.text().splitlines()), 2)

    def test_secrets_are_redacted(self):
        tail = ErrorTail()
        tail.feed('Error: Authorization: Bearer abc.def-123')
        tail.feed('RuntimeError: api_key=sk-abcdefghijkl')
        text = tail.text()
        self.assertIn('[redacted]', text)
        self.assertNotIn('abc.def-123', text)
        self.assertNotIn('sk-abcdefghijkl', text)
        self.assertEqual(redact('token=plainvalue'), 'token=[redacted]')

    def test_long_lines_are_truncated(self):
        tail = ErrorTail(max_line=40)
        tail.feed('Error ' + 'x' * 500)
        self.assertEqual(len(tail.last()), 40)

    def test_invalid_bounds_are_rejected(self):
        for kwargs in ({'limit': 0}, {'limit': True}, {'limit': -1}, {'max_line': 0}, {'max_line': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ErrorTail(**kwargs)

    def test_an_empty_tail_reports_nothing(self):
        tail = ErrorTail()
        self.assertEqual(tail.text(), '')
        self.assertEqual(tail.last(), '')

    def test_kernel_kill_and_crash_markers_are_captured(self):
        tail = ErrorTail()
        self.assertTrue(tail.feed('Killed'))
        self.assertTrue(tail.feed('Segmentation fault (core dumped)'))
        self.assertTrue(tail.feed('Process 123 aborted'))
        self.assertTrue(tail.feed('CUDA out of memory'))
        self.assertEqual(len(tail.lines()), 4)

    def test_the_recorded_file_and_status_field_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            tail = ErrorTail()
            tail.feed('INFO ignored')
            tail.feed('Error: engine failed')
            tail.feed('ValueError: bad config')
            context = {}
            record_backend_error(directory, context, tail)
            self.assertEqual(context['backend_error'], 'ValueError: bad config')
            self.assertTrue(context['backend_error_log'].endswith('backend-error.log'))
            data = json.loads((Path(directory) / 'backend-error.log').read_text())
            self.assertEqual(data['lines'], ['Error: engine failed', 'ValueError: bad config'])

    def test_an_empty_tail_writes_no_file(self):
        with tempfile.TemporaryDirectory() as directory:
            context = {}
            record_backend_error(directory, context, ErrorTail())
            self.assertEqual(context, {})
            self.assertFalse((Path(directory) / 'backend-error.log').exists())
