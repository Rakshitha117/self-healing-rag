"""Unit tests for evaluation/metrics.py."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import unittest
from evaluation.metrics import (
    average_precision_at_k,
    claim_faithfulness_score,
    classification_metrics,
    compute_benchmark_deltas,
    compute_latency_stats,
    compute_reliability_stats,
    contains_all_terms,
    context_recall,
    context_relevance_score,
    cosine_similarity,
    evaluate_abstention,
    evaluate_rank_movement,
    extract_atomic_claims,
    graded_ndcg_at_k,
    hit_at_k,
    kendall_tau_distance,
    mean_average_precision,
    mean_reciprocal_rank,
    ndcg_at_k,
    normalize_text,
    numerical_grounding_check,
    pairwise_inversions,
    precision_at_k,
    quote_validity,
    rank_biased_overlap,
    recall_at_k,
    reciprocal_rank,
    rouge_l,
    rouge_n,
    source_attribution_metrics,
    spearman_rank_correlation,
    token_overlap_f1,
)


class TestMetricsSuite(unittest.TestCase):
    """Automated unit test suite verifying mathematical evaluation metrics."""

    def test_retrieval_recall_and_precision(self):
        retrieved = ["docA", "docB", "docC", "docD"]
        relevant = {"docB", "docD", "docE"}

        # At K=2: retrieved has docA, docB. docB is relevant (1 hit out of 3 relevant items).
        self.assertEqual(recall_at_k(retrieved, relevant, k=2), round(1 / 3, 4))
        # Precision at K=2: 1 out of 2 is relevant -> 0.5
        self.assertEqual(precision_at_k(retrieved, relevant, k=2), 0.5)
        # Hit at K=2: True -> 1.0
        self.assertEqual(hit_at_k(retrieved, relevant, k=2), 1.0)

        # At K=4: retrieved has docA, docB, docC, docD. Hits = {docB, docD} (2 hits)
        self.assertEqual(recall_at_k(retrieved, relevant, k=4), round(2 / 3, 4))
        self.assertEqual(precision_at_k(retrieved, relevant, k=4), 0.5)

    def test_reciprocal_rank(self):
        retrieved = ["docA", "docB", "docC"]
        relevant = {"docB"}
        self.assertEqual(reciprocal_rank(retrieved, relevant), 0.5)

        retrieved2 = ["docB", "docA"]
        self.assertEqual(reciprocal_rank(retrieved2, relevant), 1.0)

        retrieved3 = ["docX", "docY"]
        self.assertEqual(reciprocal_rank(retrieved3, relevant), 0.0)

        self.assertEqual(mean_reciprocal_rank([0.5, 1.0, 0.0]), 0.5)

    def test_ndcg_at_k(self):
        retrieved = ["docA", "docB", "docC"]
        relevant = {"docA"}
        self.assertEqual(ndcg_at_k(retrieved, relevant, k=3), 1.0)

    def test_average_precision_and_map(self):
        retrieved = ["docA", "docB", "docC", "docD"]
        relevant = {"docB", "docD"}

        # At K=1: docA is not relevant -> AP = 0.0
        self.assertEqual(average_precision_at_k(retrieved, relevant, k=1), 0.0)

        # At K=2: docB hit at rank 2 (P@2 = 1/2 = 0.5). AP = 0.5 / min(2, 2) = 0.25
        self.assertEqual(average_precision_at_k(retrieved, relevant, k=2), 0.25)

        # At K=4: docB (P@2 = 0.5) and docD (P@4 = 2/4 = 0.5). Sum = 1.0. Denom = min(2, 4) = 2.
        self.assertEqual(average_precision_at_k(retrieved, relevant, k=4), 0.5)

        self.assertEqual(mean_average_precision([0.5, 1.0]), 0.75)

    def test_graded_ndcg(self):
        retrieved = ["docA", "docB", "docC"]
        relevance = {"docA": 2.0, "docB": 1.0, "docC": 0.0}
        self.assertEqual(graded_ndcg_at_k(retrieved, relevance, k=3), 1.0)

        # Inverted order
        retrieved_bad = ["docC", "docB", "docA"]
        self.assertLess(graded_ndcg_at_k(retrieved_bad, relevance, k=3), 1.0)

    def test_context_recall(self):
        gold_claims = [
            "Meal reimbursement is limited to INR 800 per day.",
            "Employees are allowed 18 days annual leave.",
        ]
        context = [
            "Meal reimbursement is limited to INR 800 per day for travel.",
            "Unrelated section on internet allowance.",
        ]
        res = context_recall(gold_claims, context)
        self.assertEqual(res["total_claims"], 2)
        self.assertEqual(res["attributed_claims"], 1)
        self.assertEqual(res["context_recall"], 0.5)
        self.assertEqual(len(res["unattributed_claims"]), 1)

    def test_rank_movement(self):
        # Improved: rank 4 -> rank 1
        mov = evaluate_rank_movement(4, 1)
        self.assertEqual(mov["direction"], "improved")
        self.assertEqual(mov["rank_delta"], 3)
        self.assertEqual(mov["rr_gain"], 0.75)

        # Unchanged
        mov2 = evaluate_rank_movement(2, 2)
        self.assertEqual(mov2["direction"], "unchanged")
        self.assertEqual(mov2["rank_delta"], 0)

        # Degraded: rank 1 -> rank 3
        mov3 = evaluate_rank_movement(1, 3)
        self.assertEqual(mov3["direction"], "degraded")
        self.assertEqual(mov3["rank_delta"], -2)

    def test_ranking_correlations(self):
        ranking_a = ["doc1", "doc2", "doc3", "doc4"]
        ranking_b = ["doc1", "doc2", "doc3", "doc4"]

        # Identical rankings: 0 inversions, tau=1.0, rho=1.0, rbo=1.0
        inversions = pairwise_inversions(ranking_a, ranking_b)
        self.assertEqual(inversions["inverted_pairs"], 0)
        self.assertEqual(inversions["inversion_ratio"], 0.0)
        self.assertEqual(kendall_tau_distance(ranking_a, ranking_b), 1.0)
        self.assertEqual(spearman_rank_correlation(ranking_a, ranking_b), 1.0)
        self.assertEqual(rank_biased_overlap(ranking_a, ranking_b), 1.0)

        # Fully reversed rankings: tau=-1.0, rho=-1.0
        ranking_rev = ["doc4", "doc3", "doc2", "doc1"]
        inv_rev = pairwise_inversions(ranking_a, ranking_rev)
        self.assertEqual(inv_rev["concordant_pairs"], 0)
        self.assertEqual(inv_rev["inverted_pairs"], 6)
        self.assertEqual(kendall_tau_distance(ranking_a, ranking_rev), -1.0)
        self.assertEqual(spearman_rank_correlation(ranking_a, ranking_rev), -1.0)

    def test_classification_metrics(self):
        y_true = ["CORRECT", "CORRECT", "AMBIGUOUS", "INCORRECT"]
        y_pred = ["CORRECT", "AMBIGUOUS", "AMBIGUOUS", "INCORRECT"]

        res = classification_metrics(y_true, y_pred, labels=["CORRECT", "AMBIGUOUS", "INCORRECT"])
        self.assertEqual(res["total"], 4)
        self.assertEqual(res["accuracy"], 0.75)
        self.assertIn("CORRECT", res["per_class"])
        self.assertEqual(res["confusion_matrix"]["CORRECT"]["AMBIGUOUS"], 1)

    def test_quote_validity(self):
        context = "Employees can work from home up to 2 days per week."
        self.assertTrue(quote_validity("work from home up to 2 days", context))
        self.assertTrue(quote_validity("Work From Home Up To 2 Days", context))
        self.assertFalse(quote_validity("unrelated text", context))
        self.assertFalse(quote_validity("", context))

    def test_contains_all_terms(self):
        text = "The deadline for submitting claims is 15 days from travel."
        self.assertTrue(contains_all_terms(text, ["15 days", "submitting"]))
        self.assertFalse(contains_all_terms(text, ["30 days"]))

    def test_token_overlap_f1(self):
        pred = "15 days for expense claim"
        ref = "15 days after completing trip"
        res = token_overlap_f1(pred, ref)
        self.assertGreater(res["f1"], 0.0)
        self.assertEqual(token_overlap_f1("exact match", "exact match")["f1"], 1.0)

    def test_rouge_metrics(self):
        pred = "The meal expense limit is 800 per day."
        ref = "Meal expense limit is 800 per day for all employees."

        r1 = rouge_n(pred, ref, n=1)
        self.assertGreater(r1["f1"], 0.70)
        self.assertGreater(r1["precision"], 0.80)

        r2 = rouge_n(pred, ref, n=2)
        self.assertGreater(r2["f1"], 0.50)

        rl = rouge_l(pred, ref)
        self.assertGreater(rl["f1"], 0.70)

    def test_cosine_similarity(self):
        vec_a = [1.0, 0.0, 0.0]
        vec_b = [1.0, 0.0, 0.0]
        self.assertEqual(cosine_similarity(vec_a, vec_b), 1.0)

        vec_c = [0.0, 1.0, 0.0]
        self.assertEqual(cosine_similarity(vec_a, vec_c), 0.0)

    def test_numerical_grounding(self):
        facts = ["Meal limit is INR 800 per day.", "Hotel limit is INR 4000 per night."]
        ans_ok = "The meal limit is 800 and hotel limit is 4000 [1]."
        res_ok = numerical_grounding_check(ans_ok, facts)
        self.assertTrue(res_ok["is_grounded"])

        ans_bad = "The limit is 5000 per day."
        res_bad = numerical_grounding_check(ans_bad, facts)
        self.assertFalse(res_bad["is_grounded"])
        self.assertIn("5000", res_bad["unsupported_numbers"])

    def test_source_attribution(self):
        cited = ["leave_policy.txt", "extra.txt"]
        expected = ["leave_policy.txt"]
        res = source_attribution_metrics(cited, expected)
        self.assertEqual(res["recall"], 1.0)
        self.assertEqual(res["precision"], 0.5)
        self.assertTrue(res["has_overlap"])

    def test_claim_faithfulness(self):
        claims = [
            "Meal allowance is 800 per day.",
            "Employees are allowed to trade cryptocurrency.",
        ]
        context = "Meal allowance is 800 per day. Business trips must be approved."
        res = claim_faithfulness_score(claims, context)
        self.assertEqual(res["total_claims"], 2)
        self.assertEqual(res["supported_claims"], 1)
        self.assertEqual(res["faithfulness_score"], 0.5)
        self.assertEqual(len(res["unsupported_claims"]), 1)

    def test_context_relevance(self):
        q = "What is the daily meal allowance limit?"
        chunks = [
            "Meal expenses are limited to 800 per day.",
            "Employees must upload receipts for all business trips.",
            "The office gym is open from 6am to 9pm on weekdays.",
        ]
        res = context_relevance_score(q, chunks)
        self.assertEqual(res["total_sentences"], 3)
        self.assertGreater(res["relevant_sentences"], 0)
        self.assertLess(res["relevance_score"], 1.0)
        self.assertGreater(res["noise_ratio"], 0.0)

    def test_abstention_evaluation(self):
        cases = [
            {"should_abstain": True, "status": "abstained"},
            {"should_abstain": True, "status": "abstained"},
            {"should_abstain": False, "status": "answered"},
            {"should_abstain": True, "status": "answered"},  # hallucination / failure
        ]
        res = evaluate_abstention(cases)
        self.assertEqual(res["total_cases"], 4)
        self.assertEqual(res["true_abstentions"], 2)
        self.assertEqual(res["false_answers"], 1)
        self.assertEqual(res["abstention_rate"], round(2 / 3, 4))

    def test_latency_stats(self):
        lats = [1.0, 2.0, 3.0, 4.0, 5.0]
        stats = compute_latency_stats(lats)
        self.assertEqual(stats["count"], 5)
        self.assertEqual(stats["mean"], 3.0)
        self.assertEqual(stats["median_p50"], 3.0)
        self.assertEqual(stats["min"], 1.0)
        self.assertEqual(stats["max"], 5.0)

    def test_reliability_stats(self):
        results = [
            {"status": "answered", "attempts": 1},
            {"status": "answered", "attempts": 2},
            {"status": "error", "error": "timeout"},
        ]
        rel = compute_reliability_stats(results)
        self.assertEqual(rel["total_cases"], 3)
        self.assertEqual(rel["successful_cases"], 2)
        self.assertEqual(rel["failed_cases"], 1)
        self.assertEqual(rel["error_rate"], round(1 / 3, 4))

    def test_benchmark_deltas(self):
        base = {
            "summary": {"overall_pass_rate": 0.80, "total_runtime_seconds": 10.0},
            "retrieval": {"dense": {"recall@5": 0.85, "mrr": 0.80}},
            "answer_generation": {"correctness_rate": 0.80, "grounding_rate": 0.85},
            "abstention": {"abstention_rate": 0.75, "false_answers": 2},
            "performance": {"mean": 2.5, "median_p50": 2.4, "p90": 3.0, "p95": 3.2},
        }
        cand = {
            "summary": {"overall_pass_rate": 0.95, "total_runtime_seconds": 12.0},
            "retrieval": {"hybrid": {"recall@5": 0.95, "mrr": 0.92}},
            "answer_generation": {"correctness_rate": 0.95, "grounding_rate": 0.95},
            "abstention": {"abstention_rate": 1.00, "false_answers": 0},
            "performance": {"mean": 2.8, "median_p50": 2.7, "p90": 3.5, "p95": 3.8},
        }
        deltas = compute_benchmark_deltas(base, cand)
        self.assertEqual(deltas["summary"]["overall_pass_rate"]["delta"], 0.15)
        self.assertEqual(deltas["retrieval"]["recall@5"]["delta"], 0.10)
        self.assertEqual(deltas["answer_generation"]["correctness_rate"]["delta"], 0.15)
        self.assertEqual(deltas["abstention"]["false_answers"]["delta"], -2.0)

    def test_extract_atomic_claims_short_numeric_answers(self):
        # Short numeric answers like "INR 800" (7 chars) must be retained so
        # faithfulness checks cannot vacuously pass with zero claims.
        self.assertEqual(extract_atomic_claims("INR 800"), ["INR 800"])
        self.assertEqual(extract_atomic_claims("15 days"), ["15 days"])
        self.assertEqual(extract_atomic_claims("OK"), [])
        self.assertEqual(extract_atomic_claims("In summary"), [])

        # Verify faithfulness catches a wrong short numeric claim instead of returning 1.0
        bad = claim_faithfulness_score(
            extract_atomic_claims("INR 950"),
            "Meal expenses are limited to INR 800 per day.",
        )
        self.assertEqual(bad["total_claims"], 1)
        self.assertEqual(bad["supported_claims"], 0)
        self.assertEqual(bad["faithfulness_score"], 0.0)

    def test_lazy_evaluator_import_keeps_package_lightweight(self):
        # Importing evaluation.metrics must not eagerly import evaluation.evaluators
        import evaluation

        self.assertEqual(evaluation.__version__, "2.0.0")
        self.assertNotIn("evaluation.evaluators", sys.modules)
        self.assertTrue(hasattr(evaluation, "__getattr__"))

    def test_config_allow_unverified_fallback_flag(self):
        from app.retrieval.crag_types import Config

        default_cfg = Config()
        strict_cfg = Config(allow_unverified_fallback=False)
        self.assertTrue(default_cfg.allow_unverified_fallback)
        self.assertFalse(strict_cfg.allow_unverified_fallback)


if __name__ == "__main__":
    unittest.main()

