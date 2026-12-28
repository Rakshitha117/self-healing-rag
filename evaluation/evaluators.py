"""Independent Evaluator components for the Self-Healing RAG architecture.

Implements modular evaluators for:
1. RetrievalEvaluator: Dense, BM25, and Hybrid retrieval (Recall@K, Precision@K, MRR)
2. RerankingEvaluator: Before/after ranking quality, MRR gains, and rank movements
3. GradingEvaluator: Grader classification (CORRECT, AMBIGUOUS, INCORRECT) and quote verification
4. AnswerEvaluator: Answer correctness, factual grounding, and source attribution
5. AbstentionEvaluator: Detection and rejection of out-of-domain and unanswerable queries
6. SelfHealingRagEvaluator: End-to-end orchestration, latency percentiles, reliability, and regression testing
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# Ensure pysqlite3 patch is loaded before chromadb
import sys
try:
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

from app.generation.llm import generate_answer
from app.retrieval.crag_types import Chunk, Config, Verdict
from app.retrieval.grader import grade_chunk
from app.retrieval.hybrid_search import HybridRetriever, tokenize
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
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
from query import crag

log = logging.getLogger("evaluation")


# -----------------------------------------------------------------------------
# 1. Retrieval Evaluator (Dense vs BM25 vs Hybrid)
# -----------------------------------------------------------------------------

class RetrievalEvaluator:
    """Evaluates Dense, BM25, and Hybrid retrieval on Recall@K, Precision@K, and MRR."""

    def __init__(self, vector_store: VectorStore, hybrid_retriever: Optional[HybridRetriever] = None):
        self.vector_store = vector_store
        self.hybrid = hybrid_retriever or HybridRetriever(vector_store)

    def _dense_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Run dense vector search and return structured items."""
        res = self.vector_store.search(query=query, top_k=top_k)
        items = []
        documents = res.get("documents", [[]])[0]
        metadatas = res.get("metadatas", [[]])[0]
        ids = res.get("ids", [[]])[0]
        for idx, doc in enumerate(documents):
            chunk_id = ids[idx] if idx < len(ids) else None
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            items.append({
                "id": chunk_id,
                "document": doc,
                "source": meta.get("source", meta.get("file_name", "unknown")),
                "metadata": meta,
            })
        return items

    def _bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Run BM25 keyword search and return structured items."""
        if not self.hybrid.corpus or self.hybrid.bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.hybrid.bm25.get_scores(tokens)
        ranked_indices = sorted(
            (idx for idx, s in enumerate(scores) if s > 0),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]
        items = []
        for idx in ranked_indices:
            c = self.hybrid.corpus[idx]
            meta = c.get("metadata") or {}
            items.append({
                "id": c.get("id"),
                "document": c.get("document"),
                "source": meta.get("source", meta.get("file_name", "unknown")),
                "metadata": meta,
            })
        return items

    def _hybrid_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Run hybrid RRF search and return structured items."""
        results = self.hybrid.search(
            query=query,
            dense_k=top_k,
            bm25_k=top_k,
            final_k=top_k,
        )
        items = []
        for r in results:
            meta = r.get("metadata") or {}
            items.append({
                "id": r.get("id"),
                "document": r.get("document"),
                "source": meta.get("source", meta.get("file_name", "unknown")),
                "metadata": meta,
            })
        return items

    def evaluate_case(
        self,
        case: Dict[str, Any],
        k_values: Sequence[int] = (1, 3, 5),
    ) -> Dict[str, Any]:
        """Evaluate a single test case across all three retrieval methods."""
        query = case["question"]
        expected_sources = set(case.get("expected_sources", []))
        expected_chunk_ids = set(case.get("expected_chunk_ids", []))
        relevance_map = case.get("graded_relevance") or {s: 2.0 for s in expected_sources}
        relevant_passages = case.get("relevant_passages", [])

        max_k = max(k_values)
        methods = {
            "dense": self._dense_search(query, max_k),
            "bm25": self._bm25_search(query, max_k),
            "hybrid": self._hybrid_search(query, max_k),
        }

        eval_res = {"id": case.get("id"), "question": query, "methods": {}}

        for method_name, retrieved_items in methods.items():
            retrieved_sources = [item["source"] for item in retrieved_items]
            retrieved_ids = [item["id"] for item in retrieved_items if item["id"]]

            method_metrics: Dict[str, Any] = {
                "retrieved_sources": retrieved_sources,
                "retrieved_ids": retrieved_ids,
                "mrr_source": reciprocal_rank(retrieved_sources, expected_sources),
                "map@5": average_precision_at_k(retrieved_sources, expected_sources, k=5),
                "ndcg@5": ndcg_at_k(retrieved_sources, expected_sources, k=5),
                "graded_ndcg@5": graded_ndcg_at_k(retrieved_sources, relevance_map, k=5),
            }
            if expected_chunk_ids:
                method_metrics["mrr_chunk"] = reciprocal_rank(retrieved_ids, expected_chunk_ids)

            if relevant_passages:
                docs = [item["document"] for item in retrieved_items]
                ctx_rec = context_recall(relevant_passages, docs)
                method_metrics["context_recall"] = ctx_rec["context_recall"]
            else:
                method_metrics["context_recall"] = 1.0

            for k in k_values:
                method_metrics[f"recall_source@{k}"] = recall_at_k(retrieved_sources, expected_sources, k)
                method_metrics[f"precision_source@{k}"] = precision_at_k(retrieved_sources, expected_sources, k)
                method_metrics[f"hit_source@{k}"] = hit_at_k(retrieved_sources, expected_sources, k)

                if expected_chunk_ids:
                    method_metrics[f"recall_chunk@{k}"] = recall_at_k(retrieved_ids, expected_chunk_ids, k)
                    method_metrics[f"precision_chunk@{k}"] = precision_at_k(retrieved_ids, expected_chunk_ids, k)
                    method_metrics[f"hit_chunk@{k}"] = hit_at_k(retrieved_ids, expected_chunk_ids, k)

            eval_res["methods"][method_name] = method_metrics

        return eval_res

    def evaluate_dataset(
        self,
        dataset: List[Dict[str, Any]],
        k_values: Sequence[int] = (1, 3, 5),
    ) -> Dict[str, Any]:
        """Evaluate entire retrieval dataset and compute aggregate metrics."""
        case_results = []
        for case in dataset:
            case_results.append(self.evaluate_case(case, k_values=k_values))

        summary: Dict[str, Any] = {}
        for method in ("dense", "bm25", "hybrid"):
            method_summary: Dict[str, Any] = {}
            for k in k_values:
                recalls = [c["methods"][method][f"recall_source@{k}"] for c in case_results]
                precisions = [c["methods"][method][f"precision_source@{k}"] for c in case_results]
                hits = [c["methods"][method][f"hit_source@{k}"] for c in case_results]
                method_summary[f"recall@{k}"] = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
                method_summary[f"precision@{k}"] = round(sum(precisions) / len(precisions), 4) if precisions else 0.0
                method_summary[f"hit_rate@{k}"] = round(sum(hits) / len(hits), 4) if hits else 0.0

            mrrs = [c["methods"][method]["mrr_source"] for c in case_results]
            method_summary["mrr"] = mean_reciprocal_rank(mrrs)

            map_scores = [c["methods"][method]["map@5"] for c in case_results]
            method_summary["map@5"] = mean_average_precision(map_scores)

            ndcg_scores = [c["methods"][method]["ndcg@5"] for c in case_results]
            method_summary["ndcg@5"] = round(sum(ndcg_scores) / len(ndcg_scores), 4) if ndcg_scores else 0.0

            graded_ndcg_scores = [c["methods"][method]["graded_ndcg@5"] for c in case_results]
            method_summary["graded_ndcg@5"] = round(sum(graded_ndcg_scores) / len(graded_ndcg_scores), 4) if graded_ndcg_scores else 0.0

            ctx_recalls = [c["methods"][method]["context_recall"] for c in case_results]
            method_summary["context_recall"] = round(sum(ctx_recalls) / len(ctx_recalls), 4) if ctx_recalls else 1.0

            summary[method] = method_summary

        return {
            "total_cases": len(dataset),
            "summary": summary,
            "cases": case_results,
        }


# -----------------------------------------------------------------------------
# 2. Reranking Evaluator (Cross-Encoder Ranking Improvement)
# -----------------------------------------------------------------------------

class RerankingEvaluator:
    """Evaluates cross-encoder reranking quality improvement over initial retrieval."""

    def __init__(self, vector_store: VectorStore, reranker: Reranker, hybrid_retriever: Optional[HybridRetriever] = None):
        self.vector_store = vector_store
        self.reranker = reranker
        self.hybrid = hybrid_retriever or HybridRetriever(vector_store)

    def evaluate_dataset(
        self,
        dataset: List[Dict[str, Any]],
        initial_k: int = 5,
        rerank_k: int = 3,
    ) -> Dict[str, Any]:
        """Measure ranking before and after cross-encoder reranking."""
        case_results = []

        rr_before_list = []
        rr_after_list = []
        kendall_taus = []
        spearman_rhos = []
        rbos = []
        inversion_ratios = []
        improved_count = 0
        unchanged_count = 0
        degraded_count = 0
        top1_before_hits = 0
        top1_after_hits = 0

        for case in dataset:
            query = case["question"]
            expected_sources = set(case.get("expected_sources", []))

            # Initial retrieval (hybrid)
            initial_items = self.hybrid.search(
                query=query,
                dense_k=initial_k,
                bm25_k=initial_k,
                final_k=initial_k,
            )

            docs = [item.get("document", "") for item in initial_items]
            metas = [item.get("metadata", {}) for item in initial_items]

            # Sources before reranking
            sources_before = [
                (m or {}).get("source", (m or {}).get("file_name", "unknown"))
                for m in metas
            ]

            # Rank before (1-indexed)
            rank_before = None
            for idx, s in enumerate(sources_before, start=1):
                if s in expected_sources:
                    rank_before = idx
                    break

            # Rerank
            if docs:
                reranked = self.reranker.rerank(query, docs, metas, top_k=rerank_k)
            else:
                reranked = []

            sources_after = [
                (m or {}).get("source", (m or {}).get("file_name", "unknown"))
                for _, m, _ in reranked
            ]

            # Rank after (1-indexed)
            rank_after = None
            for idx, s in enumerate(sources_after, start=1):
                if s in expected_sources:
                    rank_after = idx
                    break

            movement = evaluate_rank_movement(rank_before, rank_after)

            rr_before_list.append(movement["rr_before"])
            rr_after_list.append(movement["rr_after"])

            inv_res = pairwise_inversions(sources_before, sources_after)
            tau = kendall_tau_distance(sources_before, sources_after)
            rho = spearman_rank_correlation(sources_before, sources_after)
            rbo_val = rank_biased_overlap(sources_before, sources_after, p=0.8)

            inversion_ratios.append(inv_res["inversion_ratio"])
            kendall_taus.append(tau)
            spearman_rhos.append(rho)
            rbos.append(rbo_val)

            if movement["direction"] in ("improved", "promoted"):
                improved_count += 1
            elif movement["direction"] == "unchanged":
                unchanged_count += 1
            else:
                degraded_count += 1

            if rank_before == 1:
                top1_before_hits += 1
            if rank_after == 1:
                top1_after_hits += 1

            case_results.append({
                "id": case.get("id"),
                "question": query,
                "expected_sources": list(expected_sources),
                "sources_before": sources_before,
                "sources_after": sources_after,
                "rank_movement": movement,
                "kendall_tau": tau,
                "spearman_rho": rho,
                "rank_biased_overlap": rbo_val,
                "inversions": inv_res,
            })

        total = len(dataset)
        mrr_before = mean_reciprocal_rank(rr_before_list)
        mrr_after = mean_reciprocal_rank(rr_after_list)
        mrr_improvement = round(mrr_after - mrr_before, 4)

        return {
            "total_cases": total,
            "mrr_before": mrr_before,
            "mrr_after": mrr_after,
            "mrr_improvement": mrr_improvement,
            "top1_accuracy_before": round(top1_before_hits / total, 4) if total else 0.0,
            "top1_accuracy_after": round(top1_after_hits / total, 4) if total else 0.0,
            "mean_kendall_tau": round(sum(kendall_taus) / total, 4) if total else 1.0,
            "mean_spearman_rho": round(sum(spearman_rhos) / total, 4) if total else 1.0,
            "mean_rank_biased_overlap": round(sum(rbos) / total, 4) if total else 1.0,
            "mean_inversion_ratio": round(sum(inversion_ratios) / total, 4) if total else 0.0,
            "ranks_improved": improved_count,
            "ranks_unchanged": unchanged_count,
            "ranks_degraded": degraded_count,
            "cases": case_results,
        }


# -----------------------------------------------------------------------------
# 3. Evidence Grading Evaluator (Classification & Retry Behavior)
# -----------------------------------------------------------------------------

class EvidenceGradingEvaluator:
    """Evaluates chunk evidence grading accuracy (CORRECT/AMBIGUOUS/INCORRECT) and quote fidelity."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()

    def build_benchmark_pairs(self, vector_store: VectorStore) -> List[Dict[str, Any]]:
        """Construct benchmark grading pairs (question, chunk, expected_label)."""
        stored = vector_store.collection.get(include=["documents", "metadatas"])
        docs = stored.get("documents") or []
        metas = stored.get("metadatas") or []

        doc_by_source: Dict[str, List[str]] = {}
        for d, m in zip(docs, metas):
            s = m.get("source", "unknown")
            doc_by_source.setdefault(s, []).append(d)

        pairs = [
            # 1. Exact direct evidence -> CORRECT
            {
                "question": "What is the deadline for submitting expense reimbursement claims?",
                "chunk_text": "Expense claims must be submitted within 15 days of completing the business trip. Meal expenses are limited to INR 800 per day.",
                "source": "reimbursement_policy.txt",
                "rerank_score": 3.5,
                "expected_verdict": "CORRECT",
                "expected_quote": "Expense claims must be submitted within 15 days of completing the business trip.",
            },
            {
                "question": "How many days per week can employees work from home?",
                "chunk_text": "Employees can work from home up to 2 days per week. Employees must request work-from-home approval through the employee portal.",
                "source": "work_from_home_policy.txt",
                "rerank_score": 4.1,
                "expected_verdict": "CORRECT",
                "expected_quote": "Employees can work from home up to 2 days per week.",
            },
            {
                "question": "What is the monthly remote internet allowance for employees?",
                "chunk_text": "The company provides a monthly internet allowance of INR 1000 for eligible employees working remotely.",
                "source": "employee_benefits.txt",
                "rerank_score": 3.8,
                "expected_verdict": "CORRECT",
                "expected_quote": "The company provides a monthly internet allowance of INR 1000 for eligible employees working remotely.",
            },
            {
                "question": "How many days of annual leave can employees take annually?",
                "chunk_text": "Employees can take up to 18 days of annual leave per year. Leave should normally be requested at least 3 working days in advance.",
                "source": "leave_policy.txt",
                "rerank_score": 3.9,
                "expected_verdict": "CORRECT",
                "expected_quote": "Employees can take up to 18 days of annual leave per year.",
            },
            # 2. Related topic but wrong specific detail -> AMBIGUOUS
            {
                "question": "How many days of annual leave can employees take annually?",
                "chunk_text": "Sick Leave: Employees are eligible for 6 days of sick leave per year. A medical certificate may be required when sick leave exceeds 2 consecutive working days.",
                "source": "leave_policy.txt",
                "rerank_score": 1.2,
                "expected_verdict": "AMBIGUOUS",
                "expected_quote": "",
            },
            {
                "question": "What is the daily meal expense reimbursement limit?",
                "chunk_text": "Hotel expenses are limited to INR 4000 per night. Employees must upload original receipts with every reimbursement claim.",
                "source": "reimbursement_policy.txt",
                "rerank_score": 1.0,
                "expected_verdict": "AMBIGUOUS",
                "expected_quote": "",
            },
            {
                "question": "What is the remote internet allowance limit?",
                "chunk_text": "Employees working from home must remain available during normal working hours from 9:00 AM to 6:00 PM.",
                "source": "work_from_home_policy.txt",
                "rerank_score": 0.5,
                "expected_verdict": "AMBIGUOUS",
                "expected_quote": "",
            },
            # 3. Completely unrelated topic or below cutoff -> INCORRECT
            {
                "question": "What is the daily meal expense limit?",
                "chunk_text": "Employees can work from home up to 2 days per week. Stable internet connection required.",
                "source": "work_from_home_policy.txt",
                "rerank_score": -3.5,  # Below cutoff
                "expected_verdict": "INCORRECT",
                "expected_quote": "",
            },
            {
                "question": "What is the company maternity leave policy?",
                "chunk_text": "Employees who leave the company must return company equipment before their final working day.",
                "source": "employee_benefits.txt",
                "rerank_score": -2.8,  # Below cutoff
                "expected_verdict": "INCORRECT",
                "expected_quote": "",
            },
            {
                "question": "How many weeks of paternity leave are allowed?",
                "chunk_text": "Travel expenses: Employees can claim hotel, transportation, and meal expenses incurred during approved business travel.",
                "source": "reimbursement_policy.txt",
                "rerank_score": -2.5,
                "expected_verdict": "INCORRECT",
                "expected_quote": "",
            },
        ]
        return pairs

    def evaluate_grading_benchmark(
        self,
        benchmark_pairs: Optional[List[Dict[str, Any]]] = None,
        vector_store: Optional[VectorStore] = None,
    ) -> Dict[str, Any]:
        """Run grading evaluation on benchmark pairs."""
        if benchmark_pairs is None:
            if vector_store is None:
                vector_store = VectorStore()
            benchmark_pairs = self.build_benchmark_pairs(vector_store)

        y_true = []
        y_pred = []
        valid_quotes = 0
        total_correct_labels = 0
        case_details = []

        for pair in benchmark_pairs:
            q = pair["question"]
            expected = pair["expected_verdict"]
            chunk = Chunk(
                id="eval_chunk",
                text=pair["chunk_text"],
                source=pair.get("source", "unknown"),
                rerank_score=pair.get("rerank_score", 0.0),
            )

            # Grade chunk
            graded = grade_chunk(q, chunk, self.config)
            predicted = graded.verdict.value if graded.verdict else "INCORRECT"

            y_true.append(expected)
            y_pred.append(predicted)

            quote = graded.evidence
            is_valid_quote = True
            if predicted == "CORRECT":
                total_correct_labels += 1
                is_valid_quote = quote_validity(quote, pair["chunk_text"])
                if is_valid_quote:
                    valid_quotes += 1

            case_details.append({
                "question": q,
                "expected": expected,
                "predicted": predicted,
                "passed": expected == predicted,
                "evidence_quote": quote,
                "quote_valid": is_valid_quote,
            })

        metrics = classification_metrics(
            y_true,
            y_pred,
            labels=["CORRECT", "AMBIGUOUS", "INCORRECT"],
        )

        quote_validity_rate = (
            round(valid_quotes / total_correct_labels, 4)
            if total_correct_labels > 0
            else 1.0
        )

        metrics["quote_validity_rate"] = quote_validity_rate
        metrics["cases"] = case_details

        return metrics


# -----------------------------------------------------------------------------
# 4. Answer Generation & Grounding Evaluator
# -----------------------------------------------------------------------------

class AnswerEvaluator:
    """Evaluates end-to-end CRAG answer correctness, numerical grounding, semantic similarity, and faithfulness."""

    def __init__(
        self,
        vector_store: VectorStore,
        reranker: Reranker,
        config: Optional[Config] = None,
        pipeline_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
    ):
        self.vector_store = vector_store
        self.reranker = reranker
        self.config = config or Config()
        self.pipeline_fn = pipeline_fn
        self.hybrid = hybrid_retriever or HybridRetriever(vector_store)

    def evaluate_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single answerable test case."""
        q = case["question"]
        expected_terms = case.get("expected_answer_contains", [])
        expected_sources = case.get("expected_sources", [])
        ref_answer = case.get("expected_answer", "")

        t0 = time.perf_counter()
        if self.pipeline_fn is not None:
            result = self.pipeline_fn(q)
        else:
            result = crag(
                q,
                self.vector_store,
                self.reranker,
                self.config,
                hybrid_retriever=self.hybrid,
            )
        latency = round(time.perf_counter() - t0, 3)

        answer = result.get("answer", "")
        status = result.get("status", "unknown")
        sources = result.get("sources", [])
        retrieved_contexts = result.get("retrieved_chunks", [])

        # Correctness check: required terms present and status == "answered"
        terms_ok = contains_all_terms(answer, expected_terms)
        correctness_pass = status in ("answered", "answered_unverified") and terms_ok

        # Token F1 against reference answer
        f1_metrics = token_overlap_f1(answer, ref_answer) if ref_answer else {"precision": 1.0, "recall": 1.0, "f1": 1.0}

        # ROUGE-1 and ROUGE-L lexical overlap
        r1_metrics = rouge_n(answer, ref_answer, n=1) if ref_answer else {"f1": 1.0}
        rl_metrics = rouge_l(answer, ref_answer) if ref_answer else {"f1": 1.0}

        # Semantic embedding cosine similarity
        sem_sim = 1.0
        if ref_answer and self.vector_store and hasattr(self.vector_store, "embedding_model"):
            try:
                emb_pred = self.vector_store.embedding_model.encode(answer).tolist()
                emb_ref = self.vector_store.embedding_model.encode(ref_answer).tolist()
                sem_sim = cosine_similarity(emb_pred, emb_ref)
            except Exception:
                sem_sim = f1_metrics["f1"]

        # Source attribution metrics
        attr_metrics = source_attribution_metrics(sources, expected_sources)

        # Grounding check: verify that all numbers in answer exist in expected facts/quotes
        supporting_quotes = case.get("supporting_quotes", [])
        grounding_res = numerical_grounding_check(answer, supporting_quotes)

        # Atomic claim extraction & RAG Triad faithfulness
        claims = extract_atomic_claims(answer)
        support_text = "\n".join(supporting_quotes or retrieved_contexts or [answer])
        faithfulness_res = claim_faithfulness_score(claims, support_text)

        # Context relevance / noise ratio
        context_to_evaluate = retrieved_contexts if retrieved_contexts else supporting_quotes
        context_rel_res = context_relevance_score(q, context_to_evaluate)

        return {
            "id": case.get("id"),
            "question": q,
            "status": status,
            "answer": answer,
            "latency_seconds": latency,
            "correctness_pass": correctness_pass,
            "terms_matched": terms_ok,
            "token_f1": f1_metrics["f1"],
            "rouge_1_f1": r1_metrics["f1"],
            "rouge_l_f1": rl_metrics["f1"],
            "semantic_similarity": sem_sim,
            "faithfulness_score": faithfulness_res["faithfulness_score"],
            "context_relevance": context_rel_res["relevance_score"],
            "source_attribution": attr_metrics,
            "grounding": grounding_res,
            "claims": claims,
        }

    def evaluate_dataset(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate entire answer dataset."""
        case_results = []
        latencies = []

        for case in dataset:
            res = self.evaluate_case(case)
            case_results.append(res)
            latencies.append(res["latency_seconds"])

        total = len(dataset)
        correct_count = sum(1 for r in case_results if r["correctness_pass"])
        grounded_count = sum(1 for r in case_results if r["grounding"]["is_grounded"])
        attribution_f1s = [r["source_attribution"]["f1"] for r in case_results]

        return {
            "total_cases": total,
            "correctness_rate": round(correct_count / total, 4) if total else 0.0,
            "grounding_rate": round(grounded_count / total, 4) if total else 0.0,
            "mean_token_f1": round(sum(r["token_f1"] for r in case_results) / total, 4) if total else 0.0,
            "mean_rouge_1_f1": round(sum(r["rouge_1_f1"] for r in case_results) / total, 4) if total else 0.0,
            "mean_rouge_l_f1": round(sum(r["rouge_l_f1"] for r in case_results) / total, 4) if total else 0.0,
            "mean_semantic_similarity": round(sum(r["semantic_similarity"] for r in case_results) / total, 4) if total else 0.0,
            "mean_faithfulness": round(sum(r["faithfulness_score"] for r in case_results) / total, 4) if total else 1.0,
            "mean_context_relevance": round(sum(r["context_relevance"] for r in case_results) / total, 4) if total else 0.0,
            "mean_source_attribution_f1": round(sum(attribution_f1s) / total, 4) if attribution_f1s else 0.0,
            "latency_stats": compute_latency_stats(latencies),
            "cases": case_results,
        }


# -----------------------------------------------------------------------------
# 5. Abstention Evaluator (Rejection of Unsupported Queries)
# -----------------------------------------------------------------------------

class AbstentionEvaluator:
    """Evaluates system abstention on out-of-domain and unanswerable queries."""

    def __init__(
        self,
        vector_store: VectorStore,
        reranker: Reranker,
        config: Optional[Config] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
    ):
        self.vector_store = vector_store
        self.reranker = reranker
        self.config = config or Config()
        self.hybrid = hybrid_retriever or HybridRetriever(vector_store)

    def evaluate_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate an abstention test case."""
        q = case["question"]

        t0 = time.perf_counter()
        result = crag(
            q,
            self.vector_store,
            self.reranker,
            self.config,
            hybrid_retriever=self.hybrid,
        )
        latency = round(time.perf_counter() - t0, 3)

        status = result.get("status", "unknown")
        answer = result.get("answer", "")
        sources = result.get("sources", [])

        # The test passes if the system correctly abstains
        passed = (status == "abstained")

        return {
            "id": case.get("id"),
            "question": q,
            "reason": case.get("reason", ""),
            "status": status,
            "answer": answer,
            "sources": sources,
            "passed": passed,
            "latency_seconds": latency,
            "should_abstain": True,
        }

    def evaluate_dataset(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate entire abstention dataset."""
        case_results = []
        latencies = []

        for case in dataset:
            res = self.evaluate_case(case)
            case_results.append(res)
            latencies.append(res["latency_seconds"])

        total = len(dataset)
        abstained_count = sum(1 for r in case_results if r["passed"])

        return {
            "total_cases": total,
            "abstained_count": abstained_count,
            "abstention_rate": round(abstained_count / total, 4) if total else 1.0,
            "false_answer_count": total - abstained_count,
            "latency_stats": compute_latency_stats(latencies),
            "cases": case_results,
        }


# -----------------------------------------------------------------------------
# 6. Full Pipeline Evaluator (Comprehensive Orchestrator)
# -----------------------------------------------------------------------------

class SelfHealingRagEvaluator:
    """Master evaluator orchestrating the complete Self-Healing RAG evaluation suite."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        reranker: Optional[Reranker] = None,
        config: Optional[Config] = None,
        data_dir: Optional[Path] = None,
    ):
        self.vector_store = vector_store or VectorStore()
        self.reranker = reranker or Reranker()
        self.hybrid = HybridRetriever(self.vector_store)
        self.config = config or Config(
            low_score_cutoff=-2.0,
            max_heal_attempts=1,
            retrieval_k=5,
            rerank_k=3,
            refine_keep=4,
        )

        root = Path(__file__).resolve().parents[1]
        self.data_dir = data_dir or (root / "evaluation" / "datasets")

        self.retrieval_evaluator = RetrievalEvaluator(self.vector_store, self.hybrid)
        self.reranking_evaluator = RerankingEvaluator(self.vector_store, self.reranker, self.hybrid)
        self.grading_evaluator = EvidenceGradingEvaluator(self.config)
        self.answer_evaluator = AnswerEvaluator(
            self.vector_store,
            self.reranker,
            self.config,
            hybrid_retriever=self.hybrid,
        )
        self.abstention_evaluator = AbstentionEvaluator(
            self.vector_store,
            self.reranker,
            self.config,
            hybrid_retriever=self.hybrid,
        )

    def load_dataset(self, filename: str) -> List[Dict[str, Any]]:
        """Load a JSON dataset from evaluation/datasets/."""
        path = self.data_dir / filename
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def run_all(
        self,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Execute the full evaluation pipeline and collect comprehensive results."""
        t_start = time.perf_counter()

        retrieval_dataset = self.load_dataset("retrieval_dataset.json")
        answer_dataset = self.load_dataset("answer_dataset.json")
        abstention_dataset = self.load_dataset("abstention_dataset.json")

        all_latencies: List[float] = []
        failure_analysis: List[Dict[str, Any]] = []

        # 1. Retrieval Evaluation
        if progress_cb:
            progress_cb("Evaluating Dense, BM25, and Hybrid Retrieval...", 1, 5)
        retrieval_results = self.retrieval_evaluator.evaluate_dataset(retrieval_dataset)

        # 2. Reranking Evaluation
        if progress_cb:
            progress_cb("Evaluating Cross-Encoder Reranking Quality...", 2, 5)
        reranking_results = self.reranking_evaluator.evaluate_dataset(retrieval_dataset)

        # 3. Evidence Grading Evaluation
        if progress_cb:
            progress_cb("Evaluating Evidence Grading Classification...", 3, 5)
        grading_results = self.grading_evaluator.evaluate_grading_benchmark(vector_store=self.vector_store)

        # 4. Answer Generation Evaluation
        if progress_cb:
            progress_cb("Evaluating Answer Generation, Grounding & Attribution...", 4, 5)
        answer_results = self.answer_evaluator.evaluate_dataset(answer_dataset)
        for c in answer_results["cases"]:
            all_latencies.append(c["latency_seconds"])
            if not c["correctness_pass"]:
                failure_analysis.append({
                    "component": "answer_generation",
                    "id": c.get("id"),
                    "question": c.get("question"),
                    "status": c.get("status"),
                    "reason": f"Expected terms missing or incorrect status: answer={c.get('answer')!r}",
                })

        # 5. Abstention Evaluation
        if progress_cb:
            progress_cb("Evaluating Abstention & Hallucination Rejection...", 5, 5)
        abstention_results = self.abstention_evaluator.evaluate_dataset(abstention_dataset)
        for c in abstention_results["cases"]:
            all_latencies.append(c["latency_seconds"])
            if not c["passed"]:
                failure_analysis.append({
                    "component": "abstention",
                    "id": c.get("id"),
                    "question": c.get("question"),
                    "status": c.get("status"),
                    "reason": f"System failed to abstain on unsupported query: answer={c.get('answer')!r}",
                })

        total_eval_time = round(time.perf_counter() - t_start, 2)

        # Regression Gates check
        hybrid_rec5 = retrieval_results["summary"]["hybrid"]["recall@5"]
        rerank_mrr = reranking_results["mrr_after"]
        grading_acc = grading_results["accuracy"]
        answer_corr = answer_results["correctness_rate"]
        abstention_rate = abstention_results["abstention_rate"]

        regression_checks = [
            {
                "name": "Hybrid Recall@5",
                "threshold": ">= 0.85",
                "value": hybrid_rec5,
                "passed": hybrid_rec5 >= 0.85,
            },
            {
                "name": "Reranked MRR",
                "threshold": ">= 0.80",
                "value": rerank_mrr,
                "passed": rerank_mrr >= 0.80,
            },
            {
                "name": "Evidence Grading Accuracy",
                "threshold": ">= 0.80",
                "value": grading_acc,
                "passed": grading_acc >= 0.80,
            },
            {
                "name": "Answer Correctness Rate",
                "threshold": ">= 0.80",
                "value": answer_corr,
                "passed": answer_corr >= 0.80,
            },
            {
                "name": "Abstention Rate",
                "threshold": ">= 0.80",
                "value": abstention_rate,
                "passed": abstention_rate >= 0.80,
            },
        ]

        all_passed = all(check["passed"] for check in regression_checks)

        total_tested = len(answer_dataset) + len(abstention_dataset)
        passed_cases = total_tested - len(failure_analysis)

        summary = {
            "total_test_cases": total_tested,
            "passed_cases": passed_cases,
            "failed_cases": len(failure_analysis),
            "overall_pass_rate": round(passed_cases / total_tested, 4) if total_tested else 0.0,
            "regression_checks_passed": all_passed,
            "total_runtime_seconds": total_eval_time,
        }

        return {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "summary": summary,
            "config": {
                "low_score_cutoff": self.config.low_score_cutoff,
                "max_heal_attempts": self.config.max_heal_attempts,
                "retrieval_k": self.config.retrieval_k,
                "rerank_k": self.config.rerank_k,
                "refine_keep": self.config.refine_keep,
            },
            "retrieval": retrieval_results["summary"],
            "reranking": {
                "mrr_before": reranking_results["mrr_before"],
                "mrr_after": reranking_results["mrr_after"],
                "mrr_improvement": reranking_results["mrr_improvement"],
                "top1_accuracy_before": reranking_results["top1_accuracy_before"],
                "top1_accuracy_after": reranking_results["top1_accuracy_after"],
                "ranks_improved": reranking_results["ranks_improved"],
                "ranks_unchanged": reranking_results["ranks_unchanged"],
                "ranks_degraded": reranking_results["ranks_degraded"],
            },
            "evidence_grading": {
                "accuracy": grading_results["accuracy"],
                "macro_f1": grading_results["macro_f1"],
                "per_class": grading_results["per_class"],
                "quote_validity_rate": grading_results["quote_validity_rate"],
                "confusion_matrix": grading_results["confusion_matrix"],
            },
            "answer_generation": {
                "total_cases": answer_results["total_cases"],
                "correctness_rate": answer_results["correctness_rate"],
                "grounding_rate": answer_results["grounding_rate"],
                "mean_token_f1": answer_results["mean_token_f1"],
                "mean_rouge_1_f1": answer_results["mean_rouge_1_f1"],
                "mean_rouge_l_f1": answer_results["mean_rouge_l_f1"],
                "mean_semantic_similarity": answer_results["mean_semantic_similarity"],
                "mean_faithfulness": answer_results["mean_faithfulness"],
                "mean_context_relevance": answer_results["mean_context_relevance"],
                "mean_source_attribution_f1": answer_results["mean_source_attribution_f1"],
            },
            "abstention": {
                "total_cases": abstention_results["total_cases"],
                "abstention_rate": abstention_results["abstention_rate"],
                "false_answers": abstention_results["false_answer_count"],
            },
            "performance": compute_latency_stats(all_latencies),
            "reliability": {
                "total_executions": len(all_latencies),
                "errors": len(failure_analysis),
                "success_rate": round(passed_cases / total_tested, 4) if total_tested else 1.0,
            },
            "regression_checks": regression_checks,
            "failure_analysis": failure_analysis,
        }


# -----------------------------------------------------------------------------
# 7. Multi-Pipeline Comparative Benchmark Evaluator
# -----------------------------------------------------------------------------

class PipelineBenchmarkEvaluator:
    """Runs side-by-side comparative evaluations of multiple RAG pipeline variants:
    1. Baseline Dense RAG: Dense Chroma search -> Direct LLM generation
    2. Hybrid Search RAG: Dense + BM25 RRF -> Direct LLM generation
    3. Reranked RAG: Dense + BM25 RRF -> Cross-Encoder -> Direct LLM generation
    4. Self-Healing CRAG: Complete pipeline with grading, refinement, query healing, and verification.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        reranker: Optional[Reranker] = None,
        config: Optional[Config] = None,
    ):
        self.vector_store = vector_store or VectorStore()
        self.reranker = reranker or Reranker()
        self.hybrid = HybridRetriever(self.vector_store)
        self.config = config or Config()

    def run_dense_baseline(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """Dense-only retrieval baseline with zero reranking or healing."""
        res = self.vector_store.search(query=query, top_k=top_k)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        sources = [
            (m or {}).get("source", (m or {}).get("file_name", "unknown"))
            for m in metas
        ]
        context = "\n\n".join(docs)
        answer = generate_answer(query, context) if docs else "No relevant context found."
        return {
            "answer": answer,
            "status": "answered" if docs else "abstained",
            "sources": sorted(set(sources)),
            "retrieved_chunks": docs,
        }

    def run_hybrid_baseline(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """Hybrid search baseline (Dense + BM25) without reranking or healing."""
        results = self.hybrid.search(
            query=query,
            dense_k=top_k,
            bm25_k=top_k,
            final_k=top_k,
        )
        docs = [r["document"] for r in results]
        sources = [
            (r.get("metadata") or {}).get("source", "unknown")
            for r in results
        ]
        context = "\n\n".join(docs)
        answer = generate_answer(query, context) if docs else "No relevant context found."
        return {
            "answer": answer,
            "status": "answered" if docs else "abstained",
            "sources": sorted(set(sources)),
            "retrieved_chunks": docs,
        }

    def run_reranked_baseline(self, query: str, retrieval_k: int = 5, rerank_k: int = 3) -> Dict[str, Any]:
        """Hybrid + Cross-Encoder reranking without evidence grading or healing."""
        results = self.hybrid.search(
            query=query,
            dense_k=retrieval_k,
            bm25_k=retrieval_k,
            final_k=retrieval_k,
        )
        docs = [r["document"] for r in results]
        metas = [r.get("metadata") or {} for r in results]
        if docs:
            reranked = self.reranker.rerank(query, docs, metas, top_k=rerank_k)
            top_docs = [t for t, _, _ in reranked]
            sources = [(m or {}).get("source", "unknown") for _, m, _ in reranked]
        else:
            top_docs = []
            sources = []

        context = "\n\n".join(top_docs)
        answer = generate_answer(query, context) if top_docs else "No relevant context found."
        return {
            "answer": answer,
            "status": "answered" if top_docs else "abstained",
            "sources": sorted(set(sources)),
            "retrieved_chunks": top_docs,
        }

    def run_self_healing_crag(self, query: str) -> Dict[str, Any]:
        """Full Corrective RAG (CRAG) pipeline with grading, refinement, and self-healing."""
        return crag(
            query,
            self.vector_store,
            self.reranker,
            self.config,
            hybrid_retriever=self.hybrid,
        )

    def benchmark_comparison(
        self,
        answer_dataset: List[Dict[str, Any]],
        abstention_dataset: Optional[List[Dict[str, Any]]] = None,
        variants: Optional[Sequence[str]] = ("dense_baseline", "hybrid_baseline", "reranked_baseline", "self_healing_crag"),
    ) -> Dict[str, Any]:
        """Run all requested pipeline variants on the benchmark datasets and compute comparison deltas."""
        runners = {
            "dense_baseline": self.run_dense_baseline,
            "hybrid_baseline": self.run_hybrid_baseline,
            "reranked_baseline": self.run_reranked_baseline,
            "self_healing_crag": self.run_self_healing_crag,
        }

        selected_variants = [v for v in (variants or ()) if v in runners]
        results: Dict[str, Any] = {}

        for variant_name in selected_variants:
            runner_fn = runners[variant_name]
            ans_evaluator = AnswerEvaluator(
                vector_store=self.vector_store,
                reranker=self.reranker,
                config=self.config,
                pipeline_fn=runner_fn,
            )
            ans_metrics = ans_evaluator.evaluate_dataset(answer_dataset)

            abs_metrics = None
            if abstention_dataset:
                abs_eval_cases = []
                for case in abstention_dataset:
                    t0 = time.perf_counter()
                    out = runner_fn(case["question"])
                    lat = round(time.perf_counter() - t0, 3)
                    st = out.get("status", "unknown")
                    # Baselines that answer unsupported questions fail abstention; CRAG abstains
                    did_abstain = (st == "abstained") or ("sufficient" in out.get("answer", "").lower())
                    abs_eval_cases.append({
                        "id": case.get("id"),
                        "question": case.get("question"),
                        "status": "abstained" if did_abstain else "answered",
                        "answer": out.get("answer"),
                        "passed": did_abstain,
                        "latency_seconds": lat,
                    })
                abstained_cnt = sum(1 for c in abs_eval_cases if c["passed"])
                abs_metrics = {
                    "total_cases": len(abstention_dataset),
                    "abstained_count": abstained_cnt,
                    "abstention_rate": round(abstained_cnt / len(abstention_dataset), 4) if abstention_dataset else 1.0,
                    "false_answers": len(abstention_dataset) - abstained_cnt,
                }

            results[variant_name] = {
                "answer_generation": ans_metrics,
                "abstention": abs_metrics,
                "performance": ans_metrics["latency_stats"],
            }

        # Calculate deltas between dense_baseline and self_healing_crag
        deltas = {}
        if "dense_baseline" in results and "self_healing_crag" in results:
            deltas = compute_benchmark_deltas(
                baseline=results["dense_baseline"],
                candidate=results["self_healing_crag"],
            )

        return {
            "variants": results,
            "deltas_crag_vs_dense": deltas,
        }
