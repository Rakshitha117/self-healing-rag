"""Thread-safe service metrics with Prometheus exposition formatting."""

import threading
from collections import Counter
from typing import Dict, List


class MetricsRegistry:
    """Tracks operational counters and latencies without external dependencies."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.requests_total = 0
        self.cache_hits_total = 0
        self.cache_misses_total = 0
        self.guardrail_blocks_total = 0
        self.guardrail_sanitizations_total = 0
        self.status_counts: Counter = Counter()
        self.total_latency_ms_sum = 0.0
        self.stage_latency_sums: Counter = Counter()
        self.stage_latency_counts: Counter = Counter()

    def record_request(
        self,
        *,
        status: str,
        total_latency_ms: float,
        cache_hit: bool = False,
        guardrail_blocked: bool = False,
        guardrail_sanitized: bool = False,
        stage_latencies_ms: Dict[str, float] | None = None,
    ) -> None:
        with self._lock:
            self.requests_total += 1
            self.status_counts[status] += 1
            self.total_latency_ms_sum += max(0.0, float(total_latency_ms))
            if cache_hit:
                self.cache_hits_total += 1
            else:
                self.cache_misses_total += 1
            if guardrail_blocked:
                self.guardrail_blocks_total += 1
            if guardrail_sanitized:
                self.guardrail_sanitizations_total += 1
            if stage_latencies_ms:
                for stage, val in stage_latencies_ms.items():
                    if stage == "total_ms":
                        continue
                    self.stage_latency_sums[stage] += max(0.0, float(val))
                    self.stage_latency_counts[stage] += 1

    def render_prometheus(self) -> str:
        """Render metrics in Prometheus text exposition format (0.0.4)."""
        lines: List[str] = []
        with self._lock:
            lines.append("# HELP rag_requests_total Total RAG query requests processed.")
            lines.append("# TYPE rag_requests_total counter")
            lines.append(f"rag_requests_total {self.requests_total}")

            lines.append("# HELP rag_requests_by_status_total Requests grouped by final status.")
            lines.append("# TYPE rag_requests_by_status_total counter")
            for status, count in sorted(self.status_counts.items()):
                lines.append(f'rag_requests_by_status_total{{status="{status}"}} {count}')

            lines.append("# HELP rag_cache_hits_total Total query cache hits.")
            lines.append("# TYPE rag_cache_hits_total counter")
            lines.append(f"rag_cache_hits_total {self.cache_hits_total}")

            lines.append("# HELP rag_cache_misses_total Total query cache misses.")
            lines.append("# TYPE rag_cache_misses_total counter")
            lines.append(f"rag_cache_misses_total {self.cache_misses_total}")

            lines.append("# HELP rag_guardrail_blocks_total Queries or responses blocked by guardrails.")
            lines.append("# TYPE rag_guardrail_blocks_total counter")
            lines.append(f"rag_guardrail_blocks_total {self.guardrail_blocks_total}")

            lines.append("# HELP rag_guardrail_sanitizations_total Requests sanitized by guardrails.")
            lines.append("# TYPE rag_guardrail_sanitizations_total counter")
            lines.append(f"rag_guardrail_sanitizations_total {self.guardrail_sanitizations_total}")

            mean_ms = (
                self.total_latency_ms_sum / self.requests_total
                if self.requests_total > 0
                else 0.0
            )
            lines.append("# HELP rag_request_latency_ms_sum Cumulative end-to-end latency in ms.")
            lines.append("# TYPE rag_request_latency_ms_sum counter")
            lines.append(f"rag_request_latency_ms_sum {self.total_latency_ms_sum:.3f}")

            lines.append("# HELP rag_request_latency_ms_mean Mean end-to-end latency in ms.")
            lines.append("# TYPE rag_request_latency_ms_mean gauge")
            lines.append(f"rag_request_latency_ms_mean {mean_ms:.3f}")

            lines.append("# HELP rag_stage_latency_ms_mean Mean latency per pipeline stage in ms.")
            lines.append("# TYPE rag_stage_latency_ms_mean gauge")
            for stage in sorted(self.stage_latency_counts):
                s_mean = (
                    self.stage_latency_sums[stage] / self.stage_latency_counts[stage]
                )
                lines.append(f'rag_stage_latency_ms_mean{{stage="{stage}"}} {s_mean:.3f}')

        return "\n".join(lines) + "\n"

