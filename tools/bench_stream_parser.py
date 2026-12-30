"""CPU-only parser comparison. Run with PYTHONPATH set to each checkout."""
from statistics import median
from time import perf_counter

from budian.request_budget import SSEGate, StreamTiming


def parse(chunks):
    gate, timing = SSEGate(), StreamTiming()
    start = perf_counter()
    for chunk in chunks:
        # Keep the input identical across versions to isolate parser costs.
        timing.feed(chunk)
        gate.feed(chunk)
    elapsed = perf_counter() - start
    if not (timing.first_seen and timing.terminal and gate.saw_done):
        raise AssertionError('stream was not fully parsed')
    return elapsed * 1000


if __name__ == '__main__':
    end = b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    for events, width, chunk_size in ((128, 8, 256), (8192, 8, 1048576), (1, 900000, 64)):
        event = b'data: {"choices":[{"delta":{"content":"' + b'x' * width + b'"}}]}\n\n'
        data = event * events + end
        parts = [data[i:i+chunk_size] for i in range(0, len(data), chunk_size)]
        print(events, 'events,', len(parts), 'chunks, median ms:', median(parse(parts) for _ in range(5)))
