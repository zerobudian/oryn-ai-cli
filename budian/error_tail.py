"""Bounded, redacted tail of backend stderr for diagnostics.

Only lines that look like failures are kept, secrets are redacted, and the
buffer is bounded. Request content is not logged because the backend is started
with request logging disabled; this filter keeps the surface small regardless.
"""
from collections import deque
import re
import threading

MARKERS = ('error', 'traceback', 'exception', 'failed', 'runtimeerror', 'valueerror',
           'filenotfounderror', 'importerror', 'cuda', 'out of memory', 'oom',
           'killed', 'segmentation', 'core dumped', 'abort')
BEARER = re.compile(r'(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+')
SK_KEY = re.compile(r'(sk-)[A-Za-z0-9]{8,}')
SECRET = re.compile(r'(?i)((?:api[_-]?key|token|authorization)\s*[:=]\s*)\S+')


def redact(line):
    line = BEARER.sub(r'\1[redacted]', line)
    line = SK_KEY.sub(r'\1[redacted]', line)
    return SECRET.sub(r'\1[redacted]', line)


class ErrorTail:
    def __init__(self, limit=32, max_line=300):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError('limit must be a positive integer')
        if isinstance(max_line, bool) or not isinstance(max_line, int) or max_line <= 0:
            raise ValueError('max_line must be a positive integer')
        self._lines = deque(maxlen=limit)
        self._max_line = max_line
        self._lock = threading.Lock()

    def feed(self, line):
        line = (line or '').strip()
        if not line:
            return False
        low = line.lower()
        if not any(marker in low for marker in MARKERS):
            return False
        line = redact(line)[:self._max_line]
        with self._lock:
            self._lines.append(line)
        return True

    def lines(self):
        with self._lock:
            return list(self._lines)

    def last(self):
        with self._lock:
            return self._lines[-1] if self._lines else ''

    def text(self):
        return '\n'.join(self.lines())


def drain(stream, tail):
    """Read a binary stderr stream until EOF, feeding the filtered tail."""
    try:
        for raw in iter(stream.readline, b''):
            tail.feed(raw.decode('utf-8', 'replace'))
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
