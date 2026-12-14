"""Wall-time accounting and bounded checkpoint I/O. Full final evidence always retained."""
import json
import os
import time
import numpy as np

class Telemetry:
    def __init__(self, path, report, cp):
        self.path, self.cp = path, cp
        self.paired = os.getenv("TACTILE_PAIRED_METRICS","1") == "1"
        self.fast = os.getenv("TACTILE_STREAM_CHECKPOINT","1") == "1"
        self.metrics = report["performance"] = dict(paired=self.paired, stream_checkpoint=self.fast)
        self.trim = os.getenv('TACTILE_POOL_TRIM')=='1'
        self.metrics.update(trim=self.trim,profile=os.getenv('TACTILE_PROFILE'),
                            factor_mib=int(os.getenv("TACTILE_FACTOR_MIB","128")),
                            serial=os.getenv("TACTILE_SERIAL_PAD_SOLVES")=="1")
        self.timings = []
        self.start = None
        self.pending = 0
        self.sample_memory()

    def sample_memory(self):
        free, total = self.cp.cuda.runtime.memGetInfo()
        self.metrics["min_free_bytes"] = min(self.metrics.get("min_free_bytes",free), free)
        self.metrics["total_bytes"] = total
        self.metrics["pool_peak_bytes"] = max(self.metrics.get("pool_peak_bytes",0),
                                               self.cp.get_default_memory_pool().total_bytes())

    def begin(self):
        if self.start is None:
            self.start = time.perf_counter()

    def end(self, step, rows, save):
        if step % 20 == 0:
            self.sample_memory()
            if self.trim and self.cp.get_default_memory_pool().free_bytes() > 64 * 2**20:
                self.cp.get_default_memory_pool().free_all_blocks()
            if save:
                if self.fast:
                    # Append each row once. Keep the full checkpoint at frame 0 and on exit.
                    # A reused output path must not mix frames from an older invocation.
                    with self.path.with_suffix(".progress.jsonl").open("a" if self.pending else "w") as f:
                        for row in rows[self.pending:]:
                            f.write(json.dumps(row,allow_nan=False)+"\n")
                    self.pending = len(rows)
                if not self.fast or step % 500 == 0:
                    save()
        now = time.perf_counter()
        self.timings.append(1000*(now-self.start))
        self.start = now

    def finish(self):
        self.sample_memory()
        if self.timings:
            self.metrics.update(loop_ms=sum(self.timings),step_ms=self.timings,
                                p95_ms=float(np.percentile(self.timings,95)))
