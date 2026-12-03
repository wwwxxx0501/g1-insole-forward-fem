"""Small cumulative wall-clock counters, including unsuccessful attempts."""
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter


class Profile:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.counts = defaultdict(int)

    @contextmanager
    def measure(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += perf_counter() - start
            self.counts[name] += 1

    def snapshot(self):
        return {"seconds": dict(self.seconds), "counts": dict(self.counts)}

    def reset(self):
        self.seconds.clear()
        self.counts.clear()
