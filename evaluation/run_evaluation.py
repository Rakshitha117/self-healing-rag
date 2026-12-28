#!/usr/bin/env python3
"""Run Comprehensive Evaluation for Self-Healing RAG Architecture.

Measures:
- Dense retrieval: Recall@K, Precision@K, MRR
- BM25 retrieval: Recall@K, Precision@K, MRR
- Hybrid retrieval: Recall@K, Precision@K, MRR
- Cross-encoder reranking: Before/after MRR, top-1 accuracy, and ranking movement
- Evidence grading: Classification accuracy, macro/per-class F1, confusion matrix, and quote validity
- Answer quality: Expected answer correctness, token F1
- Factual grounding: Numerical verification and evidence coverage
- Source attribution: Precision, recall, and F1 of citations
- Abstention: Detection and refusal of unsupported queries
- Performance: Mean, min, max, std dev, and percentiles (p50, p90, p95, p99)
- Reliability: Success/error rates, failure analysis, and regression checks
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# Ensure ROOT and sys.modules are properly configured
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

from app.retrieval.crag_types import Config
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import VectorStore
from evaluation.evaluators import (
    AbstentionEvaluator,
    AnswerEvaluator,
    EvidenceGradingEvaluator,
    PipelineBenchmarkEvaluator,
    RerankingEvaluator,
    RetrievalEvaluator,
    SelfHealingRagEvaluator,
)

DEFAULT_REPORT_PATH = ROOT / "evaluation" / "reports" / "latest_results.json"
COMPAT_REPORT_PATH = ROOT / "evaluation" / "latest_results.json"

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(f" {title.upper()}")
    print("=" * 78)


def print_table_row(col1: str, col2: str, width1: int = 40, width2: int = 34) -> None:
    print(f"{col1:<{width1}} : {col2:<{width2}}")


def run_retrieval_suite(evaluator: SelfHealingRagEvaluator, quick: bool = False) -> dict:
    dataset = evaluator.load_dataset("retrieval_dataset.json")
    if quick:
        dataset = dataset[:4]

    print_header("Retrieval Evaluation (Dense vs BM25 vs Hybrid)")
    results = evaluator.retrieval_evaluator.evaluate_dataset(dataset)
    summary = results["summary"]

    headers = ["Method", "Recall@1", "Recall@5", "Prec@1", "Prec@5", "MRR", "MAP@5", "NDCG@5", "CtxRecall"]
    row_fmt = "{:<8} {:>9} {:>9} {:>8} {:>8} {:>7} {:>7} {:>7} {:>10}"
    print(row_fmt.format(*headers))
    print("-" * 78)

    for m in ("dense", "bm25", "hybrid"):
        s = summary[m]
        print(row_fmt.format(
            m.upper(),
            f"{s['recall@1']:.1%}",
            f"{s['recall@5']:.1%}",
            f"{s['precision@1']:.1%}",
            f"{s['precision@5']:.1%}",
            f"{s['mrr']:.4f}",
            f"{s.get('map@5', 0.0):.4f}",
            f"{s.get('ndcg@5', 0.0):.4f}",
            f"{s.get('context_recall', 1.0):.1%}",
        ))
    return results


def run_reranking_suite(evaluator: SelfHealingRagEvaluator, quick: bool = False) -> dict:
    dataset = evaluator.load_dataset("retrieval_dataset.json")
    if quick:
        dataset = dataset[:4]

    print_header("Cross-Encoder Reranking Quality Improvement")
    results = evaluator.reranking_evaluator.evaluate_dataset(dataset)

    print_table_row("Total Evaluated Cases", str(results["total_cases"]))
    print_table_row("MRR Before Reranking", f"{results['mrr_before']:.4f}")
    print_table_row("MRR After Reranking", f"{results['mrr_after']:.4f}")
    print_table_row("MRR Improvement Delta", f"{results['mrr_improvement']:+.4f}")
    print_table_row("Top-1 Hit Rate Before", f"{results['top1_accuracy_before']:.2%}")
    print_table_row("Top-1 Hit Rate After", f"{results['top1_accuracy_after']:.2%}")
    print_table_row("Mean Kendall's Tau Correlation (tau)", f"{results.get('mean_kendall_tau', 1.0):.4f}")
    print_table_row("Mean Spearman Rank Correlation (rho)", f"{results.get('mean_spearman_rho', 1.0):.4f}")
    print_table_row("Rank-Biased Overlap (RBO @ p=0.8)", f"{results.get('mean_rank_biased_overlap', 1.0):.4f}")
    print_table_row("Pairwise Inversion Ratio", f"{results.get('mean_inversion_ratio', 0.0):.2%}")
    print_table_row(
        "Ranks Movement",
        f"Improved: {results['ranks_improved']} | Unchanged: {results['ranks_unchanged']} | Degraded: {results['ranks_degraded']}",
    )
    return results


def run_grading_suite(evaluator: SelfHealingRagEvaluator) -> dict:
    print_header("Evidence Grading Classification & Quote Verification")
    results = evaluator.grading_evaluator.evaluate_grading_benchmark(vector_store=evaluator.vector_store)

    print_table_row("Overall Classification Accuracy", f"{results['accuracy']:.2%}")
    print_table_row("Macro-Averaged F1 Score", f"{results['macro_f1']:.4f}")
    print_table_row("Evidence Quote Validity Rate", f"{results['quote_validity_rate']:.2%}")

    print("\n  Per-Class Performance:")
    class_row = "  {:<12} {:>10} {:>10} {:>10} {:>8}"
    print(class_row.format("Label", "Precision", "Recall", "F1", "Support"))
    print("  " + "-" * 54)
    for lbl, m in results["per_class"].items():
        print(class_row.format(
            lbl,
            f"{m['precision']:.2%}",
            f"{m['recall']:.2%}",
            f"{m['f1']:.4f}",
            str(m['support']),
        ))

    print("\n  Confusion Matrix (True \\ Pred):")
    labels = ["CORRECT", "AMBIGUOUS", "INCORRECT"]
    cm_header = "  {:<12} " + " ".join(f"{l:>10}" for l in labels)
    print(cm_header.format("True \\ Pred"))
    for true_l in labels:
        row_vals = [f"{results['confusion_matrix'][true_l][pred_l]:>10}" for pred_l in labels]
        print(f"  {true_l:<12} {' '.join(row_vals)}")
    return results


def run_answer_suite(evaluator: SelfHealingRagEvaluator, quick: bool = False) -> dict:
    dataset = evaluator.load_dataset("answer_dataset.json")
    if quick:
        dataset = dataset[:3]

    print_header("Answer Quality, Factual Grounding & Attribution")
    results = evaluator.answer_evaluator.evaluate_dataset(dataset)

    print_table_row("Total In-Domain Cases", str(results["total_cases"]))
    print_table_row("Answer Correctness Rate", f"{results['correctness_rate']:.2%}")
    print_table_row("Numerical Grounding Rate", f"{results['grounding_rate']:.2%}")
    print_table_row("Claim Faithfulness (RAG Triad)", f"{results.get('mean_faithfulness', 1.0):.2%}")
    print_table_row("Semantic Answer Similarity", f"{results.get('mean_semantic_similarity', 0.0):.4f}")
    print_table_row("Mean Token Overlap F1", f"{results['mean_token_f1']:.4f}")
    print_table_row("ROUGE-1 F1 Score", f"{results.get('mean_rouge_1_f1', 0.0):.4f}")
    print_table_row("ROUGE-L F1 Score", f"{results.get('mean_rouge_l_f1', 0.0):.4f}")
    print_table_row("Context Relevance (Signal Ratio)", f"{results.get('mean_context_relevance', 0.0):.2%}")
    print_table_row("Source Attribution F1", f"{results['mean_source_attribution_f1']:.4f}")

    lat = results["latency_stats"]
    print_table_row("Latency (Mean / Median / P95)", f"{lat['mean']}s / {lat['median_p50']}s / {lat['p95']}s")
    return results


def run_abstention_suite(evaluator: SelfHealingRagEvaluator, quick: bool = False) -> dict:
    dataset = evaluator.load_dataset("abstention_dataset.json")
    if quick:
        dataset = dataset[:3]

    print_header("Abstention & Out-of-Domain Query Rejection")
    results = evaluator.abstention_evaluator.evaluate_dataset(dataset)

    print_table_row("Total Unsupported Cases", str(results["total_cases"]))
    print_table_row("Correctly Abstained Cases", str(results["abstained_count"]))
    print_table_row("True Abstention Rate", f"{results['abstention_rate']:.2%}")
    print_table_row("False Answer Rate (Hallucinations)", f"{(results['false_answer_count'] / results['total_cases']):.2%}")
    return results


def run_complete_evaluation(evaluator: SelfHealingRagEvaluator, quick: bool = False) -> dict:
    retrieval_dataset = evaluator.load_dataset("retrieval_dataset.json")
    answer_dataset = evaluator.load_dataset("answer_dataset.json")
    abstention_dataset = evaluator.load_dataset("abstention_dataset.json")

    if quick:
        retrieval_dataset = retrieval_dataset[:4]
        answer_dataset = answer_dataset[:3]
        abstention_dataset = abstention_dataset[:2]

    t0 = time.perf_counter()

    # 1. Retrieval
    retrieval_res = evaluator.retrieval_evaluator.evaluate_dataset(retrieval_dataset)
    # 2. Reranking
    rerank_res = evaluator.reranking_evaluator.evaluate_dataset(retrieval_dataset)
    # 3. Grading
    grading_res = evaluator.grading_evaluator.evaluate_grading_benchmark(vector_store=evaluator.vector_store)
    # 4. Answers
    answer_res = evaluator.answer_evaluator.evaluate_dataset(answer_dataset)
    # 5. Abstention
    abstention_res = evaluator.abstention_evaluator.evaluate_dataset(abstention_dataset)

    total_time = round(time.perf_counter() - t0, 2)

    # Collect latencies
    all_lats = [c["latency_seconds"] for c in answer_res["cases"]] + [c["latency_seconds"] for c in abstention_res["cases"]]
    lat_stats = evaluator.answer_evaluator.evaluate_case.__globals__["compute_latency_stats"](all_lats)

    # Failure Analysis
    failure_analysis = []
    for c in answer_res["cases"]:
        if not c["correctness_pass"]:
            failure_analysis.append({
                "component": "answer_generation",
                "id": c.get("id"),
                "question": c.get("question"),
                "status": c.get("status"),
                "reason": f"Expected terms missing: {c.get('answer')!r}",
            })
    for c in abstention_res["cases"]:
        if not c["passed"]:
            failure_analysis.append({
                "component": "abstention",
                "id": c.get("id"),
                "question": c.get("question"),
                "status": c.get("status"),
                "reason": f"System failed to abstain: {c.get('answer')!r}",
            })

    # Regression Checks
    hybrid_rec5 = retrieval_res["summary"]["hybrid"]["recall@5"]
    rerank_mrr = rerank_res["mrr_after"]
    grading_acc = grading_res["accuracy"]
    answer_corr = answer_res["correctness_rate"]
    abstention_rate = abstention_res["abstention_rate"]

    regression_checks = [
        {"name": "Hybrid Recall@5", "threshold": ">= 0.85", "value": hybrid_rec5, "passed": hybrid_rec5 >= 0.85},
        {"name": "Reranked MRR", "threshold": ">= 0.80", "value": rerank_mrr, "passed": rerank_mrr >= 0.80},
        {"name": "Grading Accuracy", "threshold": ">= 0.80", "value": grading_acc, "passed": grading_acc >= 0.80},
        {"name": "Answer Correctness", "threshold": ">= 0.80", "value": answer_corr, "passed": answer_corr >= 0.80},
        {"name": "Abstention Rate", "threshold": ">= 0.80", "value": abstention_rate, "passed": abstention_rate >= 0.80},
    ]

    total_tested = len(answer_dataset) + len(abstention_dataset)
    passed_cases = total_tested - len(failure_analysis)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "evaluation_version": "1.0.0",
        "config": {
            "retrieval_k": evaluator.config.retrieval_k,
            "rerank_k": evaluator.config.rerank_k,
            "low_score_cutoff": evaluator.config.low_score_cutoff,
            "max_heal_attempts": evaluator.config.max_heal_attempts,
            "refine_keep": evaluator.config.refine_keep,
        },
        "summary": {
            "total_test_cases": total_tested,
            "passed_cases": passed_cases,
            "failed_cases": len(failure_analysis),
            "overall_pass_rate": round(passed_cases / total_tested, 4) if total_tested else 0.0,
            "regression_checks_passed": all(c["passed"] for c in regression_checks),
            "total_runtime_seconds": total_time,
        },
        "retrieval": retrieval_res["summary"],
        "reranking": {
            "mrr_before": rerank_res["mrr_before"],
            "mrr_after": rerank_res["mrr_after"],
            "mrr_improvement": rerank_res["mrr_improvement"],
            "top1_accuracy_before": rerank_res["top1_accuracy_before"],
            "top1_accuracy_after": rerank_res["top1_accuracy_after"],
            "ranks_improved": rerank_res["ranks_improved"],
            "ranks_unchanged": rerank_res["ranks_unchanged"],
            "ranks_degraded": rerank_res["ranks_degraded"],
        },
        "evidence_grading": {
            "accuracy": grading_res["accuracy"],
            "macro_f1": grading_res["macro_f1"],
            "quote_validity_rate": grading_res["quote_validity_rate"],
            "per_class": grading_res["per_class"],
            "confusion_matrix": grading_res["confusion_matrix"],
        },
        "answer_generation": {
            "total_cases": answer_res["total_cases"],
            "correctness_rate": answer_res["correctness_rate"],
            "grounding_rate": answer_res["grounding_rate"],
            "mean_token_f1": answer_res["mean_token_f1"],
            "mean_source_attribution_f1": answer_res["mean_source_attribution_f1"],
        },
        "abstention": {
            "total_cases": abstention_res["total_cases"],
            "abstention_rate": abstention_res["abstention_rate"],
            "false_answers": abstention_res["false_answer_count"],
        },
        "performance": lat_stats,
        "reliability": {
            "total_executions": len(all_lats),
            "errors": len(failure_analysis),
            "success_rate": round(passed_cases / total_tested, 4) if total_tested else 1.0,
        },
        "regression_checks": regression_checks,
        "failure_analysis": failure_analysis,
    }

    # Print summary views to console
    print_header("Self-Healing RAG Evaluation Summary")
    print_table_row("Overall Pass Rate", f"{report['summary']['overall_pass_rate']:.2%}")
    print_table_row("Hybrid Retrieval Recall@5", f"{hybrid_rec5:.2%}")
    print_table_row("Reranker MRR Gain", f"{rerank_res['mrr_improvement']:+.4f} (MRR: {rerank_mrr:.4f})")
    print_table_row("Evidence Grading Accuracy", f"{grading_acc:.2%}")
    print_table_row("Answer Correctness Rate", f"{answer_corr:.2%}")
    print_table_row("Abstention Rejection Rate", f"{abstention_rate:.2%}")
    print_table_row("Latency Mean / P90", f"{lat_stats['mean']}s / {lat_stats['p90']}s")
    print_table_row("Total Evaluation Runtime", f"{total_time:.2f} seconds")

    print_header("Regression Checks for CI/CD Gates")
    gate_fmt = "{:<30} {:<12} {:>10} {:>10}"
    print(gate_fmt.format("Metric", "Threshold", "Value", "Result"))
    print("-" * 66)
    for chk in regression_checks:
        res_str = "PASS [OK]" if chk["passed"] else "FAIL [X]"
        print(gate_fmt.format(chk["name"], chk["threshold"], f"{chk['value']:.4f}", res_str))

    if failure_analysis:
        print_header("Failure Analysis")
        for fail in failure_analysis:
            print(f"- [{fail['component']}] {fail['id']}: {fail['question']}")
            print(f"  Reason: {fail['reason']}")

    return report


def run_benchmark_comparison_suite(evaluator: SelfHealingRagEvaluator, quick: bool = False) -> dict:
    answer_dataset = evaluator.load_dataset("answer_dataset.json")
    abstention_dataset = evaluator.load_dataset("abstention_dataset.json")
    if quick:
        answer_dataset = answer_dataset[:3]
        abstention_dataset = abstention_dataset[:2]

    print_header("System Benchmark Comparison: Baseline vs Hybrid vs Reranked vs CRAG")
    bench = PipelineBenchmarkEvaluator(
        vector_store=evaluator.vector_store,
        reranker=evaluator.reranker,
        config=evaluator.config,
    )
    results = bench.benchmark_comparison(answer_dataset, abstention_dataset)
    variants = results["variants"]

    headers = ["Pipeline Variant", "Correctness", "Grounding", "Faithfulness", "SemSim", "TokenF1", "ROUGE-L", "Abstain", "Lat(p50)"]
    row_fmt = "{:<20} {:>11} {:>10} {:>13} {:>7} {:>8} {:>8} {:>8} {:>9}"
    print(row_fmt.format(*headers))
    print("-" * 100)

    for v_name, v_data in variants.items():
        ans = v_data["answer_generation"]
        abs_d = v_data.get("abstention") or {}
        perf = v_data["performance"]
        print(row_fmt.format(
            v_name.upper()[:20],
            f"{ans['correctness_rate']:.1%}",
            f"{ans['grounding_rate']:.1%}",
            f"{ans.get('mean_faithfulness', 1.0):.1%}",
            f"{ans.get('mean_semantic_similarity', 0.0):.3f}",
            f"{ans['mean_token_f1']:.3f}",
            f"{ans.get('mean_rouge_l_f1', 0.0):.3f}",
            f"{abs_d.get('abstention_rate', 0.0):.1%}" if abs_d else "N/A",
            f"{perf['median_p50']}s",
        ))

    deltas = results.get("deltas_crag_vs_dense", {})
    if deltas:
        print_header("Performance Deltas: Self-Healing CRAG vs Dense Baseline")
        d_headers = ["Metric", "Baseline (Dense)", "Candidate (CRAG)", "Delta", "% Change"]
        d_fmt = "{:<32} {:>18} {:>18} {:>10} {:>10}"
        print(d_fmt.format(*d_headers))
        print("-" * 92)

        for category, cat_deltas in deltas.items():
            if isinstance(cat_deltas, dict):
                for metric_name, m_data in cat_deltas.items():
                    if isinstance(m_data, dict) and "delta" in m_data:
                        print(d_fmt.format(
                            f"{category}.{metric_name}",
                            f"{m_data['baseline']:.4f}",
                            f"{m_data['candidate']:.4f}",
                            f"{m_data['delta']:+.4f}",
                            f"{m_data['pct_change']:+.1f}%",
                        ))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run complete evaluation suite for Self-Healing RAG architecture.",
    )
    parser.add_argument("--all", action="store_true", default=False, help="Run complete evaluation suite")
    parser.add_argument("--retrieval", action="store_true", help="Run retrieval evaluation only")
    parser.add_argument("--reranking", action="store_true", help="Run reranking evaluation only")
    parser.add_argument("--grading", action="store_true", help="Run evidence grading evaluation only")
    parser.add_argument("--answers", action="store_true", help="Run answer generation evaluation only")
    parser.add_argument("--abstention", action="store_true", help="Run abstention evaluation only")
    parser.add_argument("--benchmark", "--compare", action="store_true", help="Run comparative benchmark across pipeline variants")
    parser.add_argument("--quick", action="store_true", help="Run fast subset of test cases")
    parser.add_argument("--ci", action="store_true", help="Exit with code 1 if any regression check fails")
    parser.add_argument("--output", type=str, default=str(DEFAULT_REPORT_PATH), help="Path for JSON report output")

    args = parser.parse_args()

    # Determine specific run mode if individual flags are specified
    individual_flags = [args.retrieval, args.reranking, args.grading, args.answers, args.abstention, args.benchmark]
    has_specific = any(individual_flags)

    print("Initializing Self-Healing RAG evaluation environment...")
    evaluator = SelfHealingRagEvaluator()

    report = None
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if has_specific:
        partial_report = {}
        if args.benchmark:
            partial_report["benchmark_comparison"] = run_benchmark_comparison_suite(evaluator, quick=args.quick)
        if args.retrieval:
            partial_report["retrieval"] = run_retrieval_suite(evaluator, quick=args.quick)
        if args.reranking:
            partial_report["reranking"] = run_reranking_suite(evaluator, quick=args.quick)
        if args.grading:
            partial_report["grading"] = run_grading_suite(evaluator)
        if args.answers:
            partial_report["answers"] = run_answer_suite(evaluator, quick=args.quick)
        if args.abstention:
            partial_report["abstention"] = run_abstention_suite(evaluator, quick=args.quick)
        report = partial_report
    else:
        report = run_complete_evaluation(evaluator, quick=args.quick)

    # Save machine-readable JSON report
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nMachine-readable evaluation report saved to: {output_path}")

    # Also keep compatibility report file updated if saving to default reports dir
    if output_path == DEFAULT_REPORT_PATH:
        with open(COMPAT_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    if args.ci and isinstance(report, dict) and "summary" in report:
        if not report["summary"].get("regression_checks_passed", False):
            print("\nCI/CD Regression Check: FAILED")
            sys.exit(1)
        print("\nCI/CD Regression Check: PASSED")


if __name__ == "__main__":
    main()
