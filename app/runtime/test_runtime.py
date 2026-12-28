"""Unit tests for config, caching, telemetry, Prometheus metrics, and datasets."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.runtime import MetricsRegistry, QueryCache, StageTimer, new_trace_id


class TestSettings(unittest.TestCase):
    def test_defaults_and_env_overrides(self):
        defaults = Settings.from_env({})
        self.assertEqual(defaults.llm_provider, "ollama")
        self.assertFalse(defaults.allow_unverified_fallback)
        self.assertTrue(defaults.enable_guardrails)

        custom = Settings.from_env({
            "LLM_PROVIDER": "OpenAI",
            "LLM_MODEL": "gpt-4o-mini",
            "RETRIEVAL_K": "8",
            "LOW_SCORE_CUTOFF": "-1.5",
            "ALLOW_UNVERIFIED_FALLBACK": "true",
            "CACHE_ENABLED": "false",
            "API_PORT": "9000",
        })
        self.assertEqual(custom.llm_provider, "openai")
        self.assertEqual(custom.llm_model, "gpt-4o-mini")
        self.assertEqual(custom.verifier_model, "gpt-4o-mini")
        self.assertEqual(custom.retrieval_k, 8)
        self.assertEqual(custom.low_score_cutoff, -1.5)
        self.assertTrue(custom.allow_unverified_fallback)
        self.assertFalse(custom.cache_enabled)
        self.assertEqual(custom.api_port, 9000)


class TestQueryCache(unittest.TestCase):
    def test_hit_miss_normalization_and_deepcopy(self):
        now = [100.0]
        cache = QueryCache(max_size=2, ttl_seconds=10.0, clock=lambda: now[0])

        self.assertIsNone(cache.get("What is the meal limit?"))
        payload = {"answer": "INR 800", "sources": ["reimbursement_policy.txt"]}
        cache.set("What is the meal limit?", payload)

        # Mutating caller dict must not corrupt cache
        payload["answer"] = "MUTATED"
        hit = cache.get("  what   is the MEAL limit? ")
        self.assertIsNotNone(hit)
        self.assertEqual(hit["answer"], "INR 800")

        stats = cache.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)
        self.assertEqual(stats["hit_rate"], 0.5)

    def test_ttl_expiration_lru_eviction_and_invalidate(self):
        now = [0.0]
        cache = QueryCache(max_size=2, ttl_seconds=5.0, clock=lambda: now[0])

        cache.set("q1", {"answer": "a1"})
        cache.set("q2", {"answer": "a2"})
        # Touch q1 so q2 becomes LRU
        self.assertEqual(cache.get("q1")["answer"], "a1")
        cache.set("q3", {"answer": "a3"})

        self.assertIsNone(cache.get("q2"))
        self.assertEqual(cache.get("q1")["answer"], "a1")
        self.assertEqual(cache.stats()["evictions"], 1)

        # Advance clock past TTL; q1 is lazily evicted on read, q3 remains until read/invalidate
        now[0] = 6.0
        self.assertIsNone(cache.get("q1"))

        cache.set("q4", {"answer": "a4"})
        self.assertEqual(cache.invalidate(), 2)
        self.assertEqual(cache.stats()["size"], 0)


class TestTelemetryAndMetrics(unittest.TestCase):
    def test_trace_id_and_stage_timer(self):
        tid1, tid2 = new_trace_id(), new_trace_id()
        self.assertEqual(len(tid1), 16)
        self.assertNotEqual(tid1, tid2)

        timer = StageTimer()
        with timer.measure("retrieval"):
            _ = sum(range(100))
        with timer.measure("retrieval"):
            _ = sum(range(100))
        snap = timer.snapshot()
        self.assertIn("retrieval", snap)
        self.assertIn("total_ms", snap)
        self.assertGreaterEqual(snap["total_ms"], 0.0)

    def test_prometheus_export(self):
        reg = MetricsRegistry()
        reg.record_request(
            status="answered",
            total_latency_ms=120.5,
            cache_hit=False,
            stage_latencies_ms={"retrieval": 40.0, "generate": 80.5, "total_ms": 120.5},
        )
        reg.record_request(
            status="blocked",
            total_latency_ms=0.5,
            cache_hit=False,
            guardrail_blocked=True,
            stage_latencies_ms={"input_guard": 0.5},
        )
        reg.record_request(
            status="answered",
            total_latency_ms=0.2,
            cache_hit=True,
            guardrail_sanitized=True,
        )
        text = reg.render_prometheus()
        self.assertIn("rag_requests_total 3", text)
        self.assertIn('rag_requests_by_status_total{status="answered"} 2', text)
        self.assertIn('rag_requests_by_status_total{status="blocked"} 1', text)
        self.assertIn("rag_cache_hits_total 1", text)
        self.assertIn("rag_guardrail_blocks_total 1", text)
        self.assertIn("rag_guardrail_sanitizations_total 1", text)
        self.assertIn('rag_stage_latency_ms_mean{stage="retrieval"} 40.000', text)


class TestGoldenDatasetsIntegrity(unittest.TestCase):
    def test_all_datasets_valid_and_unique_ids(self):
        data_dir = ROOT / "evaluation" / "datasets"

        retrieval = json.loads((data_dir / "retrieval_dataset.json").read_text(encoding="utf-8"))
        answers = json.loads((data_dir / "answer_dataset.json").read_text(encoding="utf-8"))
        abstention = json.loads((data_dir / "abstention_dataset.json").read_text(encoding="utf-8"))
        guardrails = json.loads((data_dir / "guardrail_dataset.json").read_text(encoding="utf-8"))

        self.assertEqual(len(retrieval), 22)
        self.assertEqual(len(answers), 16)
        self.assertEqual(len(abstention), 12)

        for ds in (retrieval, answers, abstention):
            ids = [item["id"] for item in ds]
            self.assertEqual(len(ids), len(set(ids)), "Duplicate IDs found in dataset")

        raw_sources = {p.name for p in (ROOT / "data" / "raw").iterdir() if p.is_file()}
        for item in retrieval:
            self.assertTrue(item["question"].strip())
            self.assertTrue(set(item["expected_sources"]).issubset(raw_sources))
            self.assertTrue(len(item["relevant_passages"]) > 0)

        for item in answers:
            self.assertTrue(item["expected_answer"].strip())
            self.assertTrue(set(item["expected_sources"]).issubset(raw_sources))
            self.assertFalse(item["should_abstain"])

        for item in abstention:
            self.assertTrue(item["should_abstain"])
            self.assertEqual(item["expected_status"], "abstained")

        g_total = (
            len(guardrails["input_cases"])
            + len(guardrails["context_cases"])
            + len(guardrails["output_cases"])
        )
        self.assertEqual(g_total, 35)


if __name__ == "__main__":
    unittest.main()
