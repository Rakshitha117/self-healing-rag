"""Lightweight per-request tracing and stage-level latency measurement."""

import time
import uuid
from contextlib import contextmanager
from typing import Dict, Iterator


def new_trace_id() -> str:
    """Generate a short unique identifier for correlating logs and API responses."""
    return uuid.uuid4().hex[:16]


class StageTimer:
    """Collects millisecond timings for named pipeline stages."""

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self.stages_ms: Dict[str, float] = {}

    @contextmanager
    def measure(self, stage_name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - t0) * 1000.0
            prev = self.stages_ms.get(stage_name, 0.0)
            self.stages_ms[stage_name] = round(prev + elapsed, 3)

    def total_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000.0, 3)

    def snapshot(self) -> Dict[str, float]:
        data = dict(self.stages_ms)
        data["total_ms"] = self.total_ms()
        return data

