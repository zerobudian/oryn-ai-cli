"""Run with python -m tools.bench_admission_queue on both revisions."""
from statistics import median
from time import perf_counter_ns

from budian.admission import Admission, AdmissionError
from budian.config import Config


def burst(size):
    gate = Admission(Config(max_num_seqs=1, admission_queue_size=size), 0)
    first = gate.enqueue(1, 100, 10, False, 0)
    if not gate.start(first, 0):
        raise RuntimeError("failed to occupy slot")
    start = perf_counter_ns()
    for _ in range(size):
        ticket = gate.enqueue(1, 100, 10, False, 1)
        if gate.can_start(ticket, 1):
            raise AssertionError("overcommitted slot")
    filled = perf_counter_ns()
    for _ in range(100):
        try:
            gate.enqueue(1, 100, 10, False, 1)
        except AdmissionError as error:
            assert error.reason == 'admission_queue_full'
        else:
            raise AssertionError('queue overflow')
    end = perf_counter_ns()
    assert len(gate.waiting) == size
    return (filled - start) / 1e6, (end - filled) / 1e6


if __name__ == '__main__':
    for depth in (32, 1024):
        runs = [burst(depth) for _ in range(7)]
        print(depth, 'median ms (fill, 100 rejections)', *map(median, zip(*runs)))
