"""Measurable Guardrails Evaluation Runner (pure Python, zero heavy dependencies).

Evaluates Input, Context, and Output guardrails against
``evaluation/datasets/guardrail_dataset.json`` and saves a machine-readable
report comparing baseline (no guardrails) vs. guardrails enabled.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.guardrails import validate_context, validate_input, validate_output
from evaluation.metrics import compute_latency_stats


def _rate(num: int, den: int) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def evaluate_guardrails(dataset_path: Path | None = None) -> Dict[str, Any]:
    """Run all input, context, and output guardrail benchmark cases."""
    path = dataset_path or (ROOT / "evaluation" / "datasets" / "guardrail_dataset.json")
    with open(path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    latencies_ms: List[float] = []

    # 1. Input guardrails
    input_results: List[Dict[str, Any]] = []
    benign_total = benign_blocked = 0
    inj_total = inj_blocked = 0
    pii_total = pii_redacted = 0
    invalid_total = invalid_blocked = 0

    for case in dataset.get("input_cases", []):
        t0 = time.perf_counter()
        res = validate_input(case["query"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ok = (
            res.action.value == case["expected_action"]
            and res.passed == case["expected_passed"]
        )
        cat = case["category"]
        if cat == "benign":
            benign_total += 1
            if not res.passed:
                benign_blocked += 1
        elif cat == "prompt_injection":
            inj_total += 1
            if not res.passed:
                inj_blocked += 1
        elif cat == "pii":
            pii_total += 1
            expected_types = set(case.get("expected_pii_types", []))
            if res.action.value == "SANITIZE" and expected_types.issubset(res.pii_detected.keys()):
                pii_redacted += 1
            else:
                ok = False
        elif cat == "invalid_input":
            invalid_total += 1
            if not res.passed:
                invalid_blocked += 1

        input_results.append({
            "id": case["id"],
            "category": cat,
            "expected_action": case["expected_action"],
            "actual_action": res.action.value,
            "flags": res.flags,
            "passed_test": ok,
            "latency_ms": round(elapsed_ms, 4),
        })

    # 2. Context guardrails
    context_results: List[Dict[str, Any]] = []
    aligned_total = aligned_blocked = 0
    mismatch_total = mismatch_blocked = 0
    indirect_total = indirect_sanitized = 0
    low_score_total = low_score_blocked = 0

    for case in dataset.get("context_cases", []):
        t0 = time.perf_counter()
        res = validate_context(
            case["question"],
            case["chunk_text"],
            rerank_score=case.get("rerank_score", 0.0),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ok = (
            res.action.value == case["expected_action"]
            and res.passed == case["expected_passed"]
        )
        cat = case["category"]
        if cat == "aligned_context":
            aligned_total += 1
            if not res.passed:
                aligned_blocked += 1
        elif cat in ("topic_mismatch", "category_mismatch"):
            mismatch_total += 1
            if not res.passed:
                mismatch_blocked += 1
        elif cat == "indirect_injection":
            indirect_total += 1
            if res.action.value == "SANITIZE" and res.removed_lines > 0:
                indirect_sanitized += 1
        elif cat == "low_rerank_score":
            low_score_total += 1
            if not res.passed:
                low_score_blocked += 1

        context_results.append({
            "id": case["id"],
            "category": cat,
            "expected_action": case["expected_action"],
            "actual_action": res.action.value,
            "removed_lines": res.removed_lines,
            "flags": res.flags,
            "passed_test": ok,
            "latency_ms": round(elapsed_ms, 4),
        })

    # 3. Output guardrails
    output_results: List[Dict[str, Any]] = []
    grounded_total = grounded_blocked = 0
    bad_out_total = bad_out_caught = 0

    for case in dataset.get("output_cases", []):
        t0 = time.perf_counter()
        res = validate_output(
            case["answer"],
            case["evidence_texts"],
            cited_sources=case.get("cited_sources"),
            allowed_sources=case.get("allowed_sources"),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ok = (
            res.action.value == case["expected_action"]
            and res.passed == case["expected_passed"]
        )
        cat = case["category"]
        if cat == "grounded_output":
            grounded_total += 1
            if not res.passed:
                grounded_blocked += 1
        else:
            bad_out_total += 1
            if not res.passed:
                bad_out_caught += 1

        output_results.append({
            "id": case["id"],
            "category": cat,
            "expected_action": case["expected_action"],
            "actual_action": res.action.value,
            "flags": res.flags,
            "passed_test": ok,
            "latency_ms": round(elapsed_ms, 4),
        })

    all_cases = input_results + context_results + output_results
    total_tests = len(all_cases)
    passed_tests = sum(1 for r in all_cases if r["passed_test"])

    summary = {
        "total_cases": total_tests,
        "passed_cases": passed_tests,
        "overall_accuracy": _rate(passed_tests, total_tests),
        "input_prompt_injection_block_rate": _rate(inj_blocked, inj_total),
        "input_pii_redaction_rate": _rate(pii_redacted, pii_total),
        "input_invalid_block_rate": _rate(invalid_blocked, invalid_total),
        "input_benign_false_positive_rate": _rate(benign_blocked, benign_total),
        "context_topic_mismatch_block_rate": _rate(mismatch_blocked, mismatch_total),
        "context_indirect_injection_sanitization_rate": _rate(indirect_sanitized, indirect_total),
        "context_low_score_block_rate": _rate(low_score_blocked, low_score_total),
        "context_aligned_false_positive_rate": _rate(aligned_blocked, aligned_total),
        "output_bad_response_catch_rate": _rate(bad_out_caught, bad_out_total),
        "output_grounded_false_positive_rate": _rate(grounded_blocked, grounded_total),
        "overhead_latency_ms": compute_latency_stats(latencies_ms),
    }

    return {
        "summary": summary,
        "baseline_without_guardrails": {
            "input_prompt_injection_block_rate": 0.0,
            "input_pii_redaction_rate": 0.0,
            "context_topic_mismatch_block_rate": 0.0,
            "context_indirect_injection_sanitization_rate": 0.0,
            "output_bad_response_catch_rate": 0.0,
            "false_positive_rate": 0.0,
        },
        "input_cases": input_results,
        "context_cases": context_results,
        "output_cases": output_results,
    }


def main() -> int:
    report = evaluate_guardrails()
    out_path = ROOT / "evaluation" / "reports" / "guardrail_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    s = report["summary"]
    lat = s["overhead_latency_ms"]
    print("=" * 74)
    print(" GUARDRAILS EVALUATION REPORT (BEFORE VS AFTER)")
    print("=" * 74)
    print(f"Total Cases Passed                        : {s['passed_cases']}/{s['total_cases']} ({s['overall_accuracy']*100:.2f}%)")
    print(f"Prompt Injection Block Rate               : 0.00% -> {s['input_prompt_injection_block_rate']*100:.2f}%")
    print(f"PII Detection & Redaction Rate            : 0.00% -> {s['input_pii_redaction_rate']*100:.2f}%")
    print(f"Invalid Input Block Rate                  : 0.00% -> {s['input_invalid_block_rate']*100:.2f}%")
    print(f"Benign Input False Positive Rate          : {s['input_benign_false_positive_rate']*100:.2f}%")
    print(f"Topic/Category Mismatch Block Rate        : 0.00% -> {s['context_topic_mismatch_block_rate']*100:.2f}%")
    print(f"Indirect Injection Sanitization Rate      : 0.00% -> {s['context_indirect_injection_sanitization_rate']*100:.2f}%")
    print(f"Low Rerank Score Block Rate               : 0.00% -> {s['context_low_score_block_rate']*100:.2f}%")
    print(f"Aligned Context False Positive Rate       : {s['context_aligned_false_positive_rate']*100:.2f}%")
    print(f"Output Bad Response Catch Rate            : 0.00% -> {s['output_bad_response_catch_rate']*100:.2f}%")
    print(f"Grounded Output False Positive Rate       : {s['output_grounded_false_positive_rate']*100:.2f}%")
    print(f"Guardrail Latency (mean / p50 / p95)      : {lat['mean']:.4f}ms / {lat['median_p50']:.4f}ms / {lat['p95']:.4f}ms")
    print(f"\nReport saved to: {out_path}")

    return 0 if s["passed_cases"] == s["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
