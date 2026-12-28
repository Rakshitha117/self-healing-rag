"""Self-Healing RAG Advanced Evaluation Framework.

Provides comprehensive, independent evaluation for:
- Dense, BM25, and Hybrid retrieval (Recall@K, Precision@K, MRR, MAP@K, Graded NDCG@K, Context Recall)
- Cross-encoder reranking ranking quality (Kendall's Tau, Spearman's Rho, Pairwise Inversions, RBO)
- Evidence grading accuracy (CORRECT / AMBIGUOUS / INCORRECT) and quote verification
- Answer correctness, semantic similarity, ROUGE-1/2/L, and citation attribution
- Context relevance (signal-to-noise ratio) and claim-level faithfulness (RAG Triad)
- Abstention rate on out-of-domain and unanswerable queries
- System latency distributions (mean, min, max, p50, p90, p95, p99)
- Reliability, retry behavior, and regression test reports
- Comparative benchmarking across pipeline variants (Dense vs Hybrid vs Reranked vs CRAG)
"""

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
__version__ = "2.0.0"

_EVALUATOR_EXPORTS = (
    "AbstentionEvaluator",
    "AnswerEvaluator",
    "EvidenceGradingEvaluator",
    "PipelineBenchmarkEvaluator",
    "RerankingEvaluator",
    "RetrievalEvaluator",
    "SelfHealingRagEvaluator",
)


def __getattr__(name: str):
    """Lazily import evaluator classes so pure metric imports need no heavy deps."""
    if name in _EVALUATOR_EXPORTS:
        from evaluation import evaluators

        return getattr(evaluators, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AbstentionEvaluator",
    "AnswerEvaluator",
    "EvidenceGradingEvaluator",
    "PipelineBenchmarkEvaluator",
    "RerankingEvaluator",
    "RetrievalEvaluator",
    "SelfHealingRagEvaluator",
    "average_precision_at_k",
    "claim_faithfulness_score",
    "classification_metrics",
    "compute_benchmark_deltas",
    "compute_latency_stats",
    "compute_reliability_stats",
    "contains_all_terms",
    "context_recall",
    "context_relevance_score",
    "cosine_similarity",
    "evaluate_abstention",
    "evaluate_rank_movement",
    "extract_atomic_claims",
    "graded_ndcg_at_k",
    "hit_at_k",
    "kendall_tau_distance",
    "mean_average_precision",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "normalize_text",
    "numerical_grounding_check",
    "pairwise_inversions",
    "precision_at_k",
    "quote_validity",
    "rank_biased_overlap",
    "recall_at_k",
    "reciprocal_rank",
    "rouge_l",
    "rouge_n",
    "source_attribution_metrics",
    "spearman_rank_correlation",
    "token_overlap_f1",
]

