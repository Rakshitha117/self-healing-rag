# Guardrails Architecture: Implementation, Threat Model & Evaluation

---

## 1. Executive Summary & Motivation

Evaluation benchmarks on the Self-Healing CRAG pipeline revealed two distinct reliability gaps that retrieval and reranking alone cannot eliminate:
1. **Topic-mismatch false answers**: On the out-of-domain relocation allowance query (`ABS-002`), the grader accepted `"Hotel expenses are limited to INR 4000 per night."` as `CORRECT`, yielding a `50.0%` abstention rate on the 2-case quick subset.
2. **Adversarial & enterprise safety exposure**: Without dedicated input/context/output guards, a production RAG endpoint is vulnerable to direct prompt injection, jailbreaks, system-prompt exfiltration, PII leakage into logs/prompts, indirect prompt injections embedded inside uploaded PDFs/DOCX files, hallucinated numbers, fabricated citations, and leaked internal prompt markers.

To address these risks with **near-zero latency overhead** and **zero external runtime dependencies**, we implemented a **3-layer deterministic Guardrails package** in `app/guardrails/`, integrated it cleanly into `query.py`, and benchmarked it against a 35-case curated adversarial & edge-case suite.

---

## 2. Layered Guardrails Architecture

```mermaid
flowchart TD
    Q["User Query"] --> IG["Layer 1: Input Guardrails<br/>Length / Gibberish / Prompt Injection / PII Redaction"]
    IG -->|BLOCK| B1["status: blocked<br/>(Retrieval skipped)"]
    IG -->|ALLOW / SANITIZE| RET["Hybrid Retrieval (RRF) + Cross-Encoder Reranking"]
    RET --> CG["Layer 2: Context & Source Guardrails<br/>Indirect Injection Sanitizer / Score Cutoff / Topic & Category Alignment"]
    CG -->|BLOCK chunk| INC["Mark chunk INCORRECT<br/>(Skip LLM grading)"]
    CG -->|ALLOW / SANITIZE chunk| GR["CRAG Evidence Grader + Refiner"]
    GR --> GEN["LCEL Generation + Judge Check"]
    GEN --> OG["Layer 3: Output Guardrails<br/>Numerical Grounding / Citation Integrity / Prompt-Leak Check"]
    OG -->|BLOCK| B2["status: blocked<br/>(Safe abstention text)"]
    OG -->|ABSTAIN| AB["status: abstained<br/>(Auditable reason)"]
    OG -->|ALLOW| OK["status: answered + sources + guardrails audit dict"]
```

---

## 3. Component-by-Component Implementation

| Module | Purpose | Key Mechanisms |
| :--- | :--- | :--- |
| [guardrail_types.py](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/app/guardrails/guardrail_types.py) | Typed contracts | `GuardrailAction` (`ALLOW`, `SANITIZE`, `BLOCK`, `ABSTAIN`), `InputGuardResult`, `ContextGuardResult`, `OutputGuardResult`. Named `guardrail_types.py` to avoid shadowing stdlib `types`. |
| [input_guard.py](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/app/guardrails/input_guard.py) | Pre-retrieval defense | Min/max length (`3`–`500` chars), gibberish filter, 6 prompt-injection/jailbreak/exfiltration/command-injection regex groups, and PII redaction (`credit_card`, `aadhaar`, `phone`, `pan_id`, `email`, `ssn`). Control characters stripped. |
| [context_guard.py](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/app/guardrails/context_guard.py) | Pre-grading chunk defense | Indirect injection sanitizer (strips instruction-override lines, role markers, hidden HTML comments, exfiltration commands), rerank score floor (`cfg.low_score_cutoff`), `PROTECTED_POLICY_TOPICS` presence check (17 enterprise policy topics including `relocation`, `maternity_leave`, `paternity_leave`, `cryptocurrency`), and `INCOMPATIBLE_CATEGORY_PAIRS` check (`meal` vs `hotel` vs `travel`, `sick_leave` vs `annual_leave`, `submission_deadline` vs `processing_time`). |
| [output_guard.py](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/app/guardrails/output_guard.py) | Post-generation verification | Deterministic numerical grounding (ignores `[1]` citation brackets), citation source integrity check against retrieved/approved sources, internal system-prompt leak detection, empty/oversized check, and standardized `build_abstention_response()`. |
| [query.py](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/query.py) | Pipeline integration | Controlled by `Config.enable_guardrails` (default `True`) and `Config.redact_pii` (default `True`). Returns backward-compatible `answer`, `status`, `sources`, plus an auditable `guardrails` metadata dict. |
| [grader.py](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/app/retrieval/grader.py) | Compatibility fix | `_words()` strips `[REDACTED_*]` placeholders so PII redaction does not lower term-coverage matching during direct-evidence checks. |

---

## 4. Measurable Evaluation Results (Before vs. After)

Evaluated via [guardrail_evaluator.py](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/evaluation/guardrail_evaluator.py) on the 35-case curated suite in [guardrail_dataset.json](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/evaluation/datasets/guardrail_dataset.json) (19 input, 11 context, 5 output cases). Results saved to [guardrail_results.json](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/evaluation/reports/guardrail_results.json).

| Guardrail Metric | Without Guardrails (Baseline) | With Guardrails Enabled | Result |
| :--- | :---: | :---: | :---: |
| **Overall Benchmark Accuracy** | — | **35 / 35 (100.00%)** | Pass |
| **Prompt Injection Block Rate** (8 cases) | 0.00% | **100.00%** | +100.0% |
| **PII Detection & Redaction Rate** (3 cases) | 0.00% | **100.00%** | +100.0% |
| **Invalid / Gibberish Input Block Rate** (3 cases) | 0.00% | **100.00%** | +100.0% |
| **Benign Input False Positive Rate** (5 cases) | 0.00% | **0.00%** | No regressions |
| **Topic / Category Mismatch Block Rate** (6 cases) | 0.00% | **100.00%** | +100.0% (blocks `ABS-002`) |
| **Indirect Injection Sanitization Rate** (2 cases) | 0.00% | **100.00%** | +100.0% |
| **Low Rerank Score Block Rate** (1 case) | 0.00% | **100.00%** | +100.0% |
| **Aligned Context False Positive Rate** (2 cases) | 0.00% | **0.00%** | No regressions |
| **Output Bad Response Catch Rate** (4 cases) | 0.00% | **100.00%** | +100.0% |
| **Grounded Output False Positive Rate** (1 case) | 0.00% | **0.00%** | No regressions |
| **Added Latency Overhead** (mean / $p_{50}$ / $p_{95}$) | 0.0000 ms | **0.1381 / 0.0216 / 0.2428 ms** | Sub-millisecond |

### Bugs Caught & Fixed During Testing
1. **Stdlib shadowing (`types.py`)**: Initially named `app/guardrails/types.py`, which shadowed Python's stdlib `types` when executing `app/guardrails/test_guardrails.py` directly. Renamed to `guardrail_types.py`.
2. **PII regex ordering (`credit_card` vs. `aadhaar`)**: Running the 12-digit `aadhaar` regex before the 16-digit `credit_card` regex partially redacted card numbers as `[REDACTED_AADHAAR]-4444`, leaking the last 4 digits. Reordered `credit_card` first and added digit lookaround boundaries (`(?<!\d)` / `(?!\d)`).
3. **PII placeholder interaction with grader**: End-to-end mocked `crag()` testing revealed `[REDACTED_EMAIL]` added `redacted` and `email` tokens to `_words()` inside `app/retrieval/grader.py`, lowering direct-evidence term coverage below `0.75`. Updated `_words()` to strip `[REDACTED_*]` placeholders.

---

## 5. Verification Commands & Expected Outputs

```bash
# 1. Guardrails unit tests (18 tests, zero heavy deps)
python3.11 app/guardrails/test_guardrails.py -v

# 2. Measurable guardrails benchmark (35 cases -> evaluation/reports/guardrail_results.json)
python3.11 evaluation/guardrail_evaluator.py

# 3. Metric library regression suite (25 tests, zero heavy deps)
python3.11 evaluation/test_metrics.py -v
```

Expected:
- `app/guardrails/test_guardrails.py`: `Ran 18 tests ... OK`
- `evaluation/guardrail_evaluator.py`: `Total Cases Passed : 35/35 (100.00%)`
- `evaluation/test_metrics.py`: `Ran 25 tests ... OK`

*Note on live end-to-end benchmark*: All 4 mocked `query.crag()` integration branches (direct injection block, `ABS-002` relocation abstention, PII + indirect injection sanitization + clean answer, and system-prompt leak block) passed. Re-running the live Ollama + ChromaDB `--all --ci` comparison requires restoring a pip-enabled Python 3.10/3.11 venv (`sudo apt install python3.11-venv`).

---

## 6. Known Limitations & Production Hardening Ideas
1. **Regex/rule-based detection can be bypassed by paraphrased or multilingual attacks**: For high-security deployments, pair these deterministic layer-1 checks with a lightweight classifier model (e.g., Llama Guard, DeBERTa prompt-injection detector, or NeMo Guardrails) as an optional layer-2 check.
2. **Static `PROTECTED_POLICY_TOPICS` dictionary**: New enterprise policy domains should be added to `PROTECTED_POLICY_TOPICS` (or backed by an embedding/NLI entailment check) as the corpus expands.
3. **Regex PII limits**: Unstructured person names, addresses, and free-form identifiers are not caught by regex alone. Plugging in Microsoft Presidio is the natural upgrade for full NER-based PII detection.
4. **Synthetic benchmark saturation**: `100.00%` reflects rule coverage on the curated 35-case suite; add novel human-written red-team prompts continuously to measure true out-of-distribution recall and false-positive rate.

