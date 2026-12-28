# Self-Healing RAG: Complete Evaluation Architecture & Project Structure

## 1. Executive Summary & Motivation

In enterprise Retrieval-Augmented Generation (RAG) systems, reliability is not a single scalar metric. Standard RAG architectures often suffer from hidden points of failure:
1. **Retrieval Blindspots**: Semantic dense embeddings miss exact keywords (e.g., policy numbers like `INR 800` or `15 days`), while keyword search (BM25) fails on paraphrases.
2. **Suboptimal Ordering**: Initial vector search prioritizes broad semantic similarity rather than precision relevance.
3. **Evidence Hallucinations**: Standard generators synthesize plausible answers even when retrieved context lacks the factual premise.
4. **Failure to Abstain**: Without an explicit evidence grading mechanism, out-of-domain questions elicit deceptive or fabricated answers.
5. **Silent Latency Spikes**: Healing retries and multi-stage re-ranking add computational overhead that must be monitored through percentile latency distributions ($p_{50}, p_{90}, p_{95}, p_{99}$).

To solve this, we implemented a **modular, independent Evaluation Framework** in `Self-Healing-Rag/evaluation/`. Rather than ad-hoc scripts measuring one metric at a time, this framework decouples measurement from the application code, providing end-to-end evaluation of **retrieval, reranking, evidence grading, answer generation, factual grounding, abstention, latency, and reliability**.

---

## 2. Complete Project Directory Structure

```text
Self-Healing-Rag/
│
├── app/                                # Core Application Architecture
│   ├── generation/
│   │   ├── __init__.py
│   │   └── llm.py                      # LLM generation interface via local Ollama
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── chunker.py                  # Recursive text and policy chunking
│   │   └── loader.py                   # Multi-format document loader (PDF, TXT, DOCX)
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── crag_types.py               # Data models: Chunk, Config, Verdict (CORRECT, AMBIGUOUS, INCORRECT)
│   │   ├── grader.py                   # Rule-based and LLM evidence grader with quote verification
│   │   ├── healer.py                   # Self-healing query reformulation strategies (decompose, step-back, hyde, keywords)
│   │   ├── hybrid_search.py            # Reciprocal Rank Fusion (RRF) combining Chroma dense search & BM25Okapi
│   │   ├── query_rewriter.py           # Standalone query expansion and rewrites
│   │   ├── refiner.py                  # Fact extraction retaining verified quotes
│   │   ├── reranker.py                 # CrossEncoder (cross-encoder/ms-marco-MiniLM-L-6-v2) scoring
│   │   ├── search.py                   # Basic search abstractions
│   │   └── vector_store.py             # Persistent ChromaDB client with all-MiniLM-L6-v2 embeddings
│   └── schemas/
│       └── __init__.py                 # Data validation schemas
│
├── data/                               # Enterprise Knowledge Base & Storage
│   ├── chroma_db/                      # Persistent Chroma vector store SQLite database
│   ├── evaluation/
│   │   └── retrieval_test_cases.json   # Legacy retrieval test cases
│   ├── processed/                      # Intermediate processed artifacts
│   └── raw/                            # Source documents:
│       ├── employee_benefits.txt       # Health insurance, remote allowance, equipment policy
│       ├── employee_handbook.pdf       # General enterprise policies
│       ├── leave_policy.txt            # Annual leave, sick leave, carry forward, probation
│       ├── reimbursement_policy.txt    # Meal limits, hotel caps, receipt submission deadlines
│       ├── travel_policy.pdf           # Travel allowance guidelines
│       └── work_from_home_policy.txt   # WFH allowances, core hours, request approvals
│
├── evaluation/                         # [NEW] Independent Evaluation Framework
│   ├── __init__.py                     # Package declaration
│   ├── datasets/                       # Golden evaluation benchmark datasets
│   │   ├── retrieval_dataset.json      # 14 test cases with expected sources & chunk IDs
│   │   ├── answer_dataset.json         # 10 in-domain QA cases with expected terms & quotes
│   │   └── abstention_dataset.json     # 8 out-of-domain unanswerable queries
│   ├── metrics.py                      # Pure mathematical & statistical evaluation library
│   ├── evaluators.py                   # Decoupled component evaluators
│   ├── run_evaluation.py               # Comprehensive CLI runner with CI/CD regression gates
│   ├── test_metrics.py                 # Unit test suite verifying metric computations
│   └── reports/
│       └── latest_results.json         # Machine-readable evaluation report
│
├── docs/                               # Architecture and engineering documentation
│   └── EVALUATION_ARCHITECTURE.md      # Detailed evaluation guide and architectural specifications
│
├── ingest.py                           # Document ingestion CLI into ChromaDB
├── query.py                            # End-to-end CRAG pipeline execution
├── questions.txt                       # Example natural language questions
├── evaluate_retrieval.py               # Legacy retrieval evaluation script
├── test_grader.py                      # Standalone grader unit tests
├── test_rewriter.py                    # Standalone rewriter unit tests
└── requirements.txt                    # Project dependencies
```

---

## 3. What Was Implemented & Why

### Component 1: Golden Benchmark Datasets (`evaluation/datasets/`)

| File | Contents | Purpose & Why It Was Added |
| :--- | :--- | :--- |
| `retrieval_dataset.json` | 14 test cases across reimbursement, leave, WFH, and benefits policies with `expected_sources` and `expected_chunk_ids`. | Tests whether retrieval algorithms (Dense, BM25, Hybrid) successfully isolate the specific relevant chunks without being confused by neighboring sections. |
| `answer_dataset.json` | 10 comprehensive answerable questions with `expected_answer`, `expected_answer_contains`, `expected_sources`, and `supporting_quotes`. | Measures end-to-end response generation, keyword accuracy, token overlap F1, and factual grounding against gold standards. |
| `abstention_dataset.json` | 8 out-of-domain/unsupported queries (maternity leave, pet policy, cryptocurrency, laptop refresh cycles, relocation allowance). | Tests whether the system **correctly refuses to answer** when documents lack evidence, preventing dangerous hallucinations in an enterprise context. |

---

### Component 2: Pure Metrics Engine (`evaluation/metrics.py`)

A pure mathematical library completely independent of Chroma or LLM dependencies:

1. **Retrieval Metrics**:
   - `recall_at_k(retrieved, relevant, k)`: Fraction of gold chunks/sources retrieved within the top $K$.
   - `precision_at_k(retrieved, relevant, k)`: Proportion of top $K$ items that are relevant.
   - `hit_at_k(retrieved, relevant, k)`: Binary hit indicator (Success@K).
   - `reciprocal_rank` & `mean_reciprocal_rank(MRR)`: Measures how high the first relevant document is placed ($1 / \text{rank}$).
   - `ndcg_at_k`: Normalized Discounted Cumulative Gain accounting for rank positions.

2. **Reranking Metrics**:
   - `evaluate_rank_movement(rank_before, rank_after)`: Calculates rank delta, MRR difference, and categorizes transitions (`improved`, `unchanged`, `degraded`, `promoted`, `dropped`).

3. **Evidence Grading Metrics**:
   - `classification_metrics(y_true, y_pred, labels)`: Accuracy, macro-averaged precision/recall/F1, per-class metrics, and full $3 \times 3$ confusion matrix for `CORRECT`, `AMBIGUOUS`, and `INCORRECT`.
   - `quote_validity(quote, context)`: Checks that quotes extracted by the grader are verbatim substrings of the source chunk.

4. **Answer Quality & Grounding Metrics**:
   - `contains_all_terms(answer, terms)`: Verifies presence of required policy numbers and terms.
   - `token_overlap_f1(pred, ref)`: Standard token-level precision, recall, and F1 score.
   - `numerical_grounding_check(answer, facts)`: Deterministic extraction of all numbers and dates from the answer, verifying that every number appears in supporting facts (filtering out bracket citations like `[1]`).
   - `source_attribution_metrics(cited, expected)`: Precision, recall, and F1 of document citations.

5. **Abstention Metrics**:
   - `evaluate_abstention(cases)`: Computes True Abstention Rate, False Answer Rate (hallucinations), and overall abstention accuracy.

6. **Latency & Reliability Metrics**:
   - `compute_latency_stats(latencies)`: Mean, min, max, standard deviation, and percentiles ($p_{50}, p_{90}, p_{95}, p_{99}$).
   - `compute_reliability_stats(results)`: Total executions, error rate, success rate, and retry attempt distributions.

---

### Component 3: Modular Evaluators (`evaluation/evaluators.py`)

Decoupled evaluator classes designed for targeted inspection:

1. **`RetrievalEvaluator`**:
   - Runs Dense, BM25, and Hybrid RRF searches side-by-side on the same query set.
   - Demonstrates the empirical advantage of Hybrid search over Dense-only or BM25-only retrieval.

2. **`RerankingEvaluator`**:
   - Compares initial retrieved candidate lists against Cross-Encoder reranked lists.
   - Quantifies the MRR gain and top-1 hit rate improvement achieved by the Cross-Encoder.

3. **`EvidenceGradingEvaluator`**:
   - Tests the CRAG evidence grader on curated benchmark pairs (exact matches, ambiguous policy overlaps, and irrelevant chunks).
   - Validates quote extraction accuracy and classification reliability.

4. **`AnswerEvaluator`**:
   - Evaluates end-to-end CRAG generation on `answer_dataset.json`.
   - Validates response correctness, numerical grounding, and citation attribution.

5. **`AbstentionEvaluator`**:
   - Runs queries against `abstention_dataset.json`.
   - Confirms that queries without supporting evidence result in `status="abstained"`.

6. **`SelfHealingRagEvaluator`**:
   - Master orchestrator that executes the full suite, collects latency percentiles, conducts failure analysis, and checks CI/CD regression thresholds.

---

### Component 4: Unified CLI Runner & CI/CD Readiness (`evaluation/run_evaluation.py`)

A unified command-line tool with clean table outputs and CI/CD gate checks:
- **Flexible Execution Modes**:
  - `python evaluation/run_evaluation.py` (Full complete evaluation)
  - `python evaluation/run_evaluation.py --retrieval` (Retrieval only)
  - `python evaluation/run_evaluation.py --reranking` (Reranking only)
  - `python evaluation/run_evaluation.py --grading` (Evidence grading only)
  - `python evaluation/run_evaluation.py --answers` (Answer generation & grounding only)
  - `python evaluation/run_evaluation.py --abstention` (Abstention only)
  - `python evaluation/run_evaluation.py --quick` (Fast subset for rapid iteration)
  - `python evaluation/run_evaluation.py --ci` (CI/CD mode: exits with non-zero code if thresholds fail)
  - `python evaluation/run_evaluation.py --output <path>` (Custom report path)

- **Regression Gates**:
  1. Hybrid Recall@5 $\ge 0.85$
  2. Reranked MRR $\ge 0.80$
  3. Evidence Grading Accuracy $\ge 0.80$
  4. Answer Correctness Rate $\ge 0.80$
  5. Abstention Rate $\ge 0.80$

---

## 4. Evaluation Flow Architecture

```mermaid
flowchart TD
    subgraph Datasets ["Benchmark Datasets"]
        D1["retrieval_dataset.json"]
        D2["answer_dataset.json"]
        D3["abstention_dataset.json"]
    end

    subgraph RetrievalStage ["Stage 1: Multi-Modal Retrieval"]
        R1["Dense Search (Chroma)"]
        R2["BM25 Search (Keyword)"]
        R3["Hybrid Search (RRF)"]
        D1 --> R1 & R2 & R3
        R1 & R2 & R3 --> M_RET["Recall@K / Precision@K / MRR"]
    end

    subgraph RerankStage ["Stage 2: Cross-Encoder Reranking"]
        RR1["Pre-Rerank Rank R_before"]
        RR2["CrossEncoder ms-marco"]
        RR3["Post-Rerank Rank R_after"]
        R3 --> RR1 --> RR2 --> RR3
        RR3 --> M_RR["MRR Gain & Rank Delta"]
    end

    subgraph GradingStage ["Stage 3: Evidence Grading & Self-Healing"]
        G1["grade_chunk: Rule & LLM"]
        G2{"Verdict"}
        G3["CORRECT: Refine & Quote"]
        G4["AMBIGUOUS / INCORRECT"]
        G5["Healing: Decompose / HyDE / Step-Back"]
        RR3 --> G1 --> G2
        G2 -->|CORRECT| G3
        G2 -->|AMBIGUOUS/INCORRECT| G4 --> G5 --> R3
    end

    subgraph AnswerStage ["Stage 4: Generation & Grounding"]
        A1["LLM Generation"]
        A2["Numerical Grounding Check"]
        A3["LLM Judge Verification"]
        D2 --> A1
        G3 --> A1
        A1 --> A2 & A3
        A2 & A3 --> M_ANS["Correctness, Grounding, Citations"]
    end

    subgraph AbstentionStage ["Stage 5: Abstention Rejection"]
        D3 --> G1
        G4 -->|Max Retries Exhausted| ABS["status: abstained"]
        ABS --> M_ABS["Abstention Rate & Zero Hallucination"]
    end

    subgraph ReportingStage ["Stage 6: Comprehensive Report"]
        M_RET & M_RR & G1 & M_ANS & M_ABS --> REP["evaluation/reports/latest_results.json"]
        REP --> CI["CI/CD Regression Gates & Latency Stats"]
    end
```

---

## 5. Summary of Key Files Created

1. `evaluation/__init__.py`: Package entrypoint.
2. `evaluation/datasets/retrieval_dataset.json`: 14 benchmark test cases with source and chunk ground truths.
3. `evaluation/datasets/answer_dataset.json`: 10 benchmark QA pairs with expected answers, keywords, and quotes.
4. `evaluation/datasets/abstention_dataset.json`: 8 unsupported/out-of-scope queries for hallucination detection.
5. `evaluation/metrics.py`: Mathematical metrics library (Retrieval, Reranking, Grading, Grounding, Latency, Reliability).
6. `evaluation/evaluators.py`: Decoupled component evaluators and master pipeline orchestrator.
7. `evaluation/test_metrics.py`: 13 automated unit tests validating all metric calculation logic.
8. `evaluation/run_evaluation.py`: Production CLI runner with individual flags, formatted terminal tables, and CI/CD gates.
9. `evaluation/reports/latest_results.json`: Standardized machine-readable evaluation report output.

