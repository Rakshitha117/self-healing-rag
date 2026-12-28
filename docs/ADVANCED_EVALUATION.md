# Advanced RAG Evaluation Framework: Architecture, Mathematical Formulations, and Empirical Benchmarks

---

## 1. Executive Summary & Problem Formulation

In enterprise Retrieval-Augmented Generation (RAG) systems, reliability cannot be reduced to a single scalar metric such as accuracy or token overlap. Production RAG pipelines exhibit subtle, multi-stage degradation failure modes across their lifecycle:

1. **Retrieval Blindspots**: Standard semantic dense embeddings (e.g., bi-encoders) excel at conceptual matching but frequently fail on exact keywords, policy limits, numerical thresholds (e.g., `INR 800`, `15 days`), and acronyms. Conversely, sparse lexical search (e.g., BM25) fails on paraphrases and semantic synonymy.
2. **Suboptimal Candidate Ordering**: Initial vector retrieval prioritizes coarse semantic proximity rather than fine-grained relevance to the question's premise.
3. **Evidence Hallucination & Fact Drift**: Standard generative LLMs generate fluent, authoritative-sounding answers even when the retrieved context lacks sufficient evidence or contradicts the user's premise.
4. **Failure to Abstain on Out-of-Domain Queries**: Without explicit evidence grading and ambiguity detection, systems fabricate answers when asked unsupported questions (e.g., employee asking for cryptocurrency benefits or pet relocation).
5. **Ranking Instability & Inversion**: When rerankers or hybrid fusion strategies are applied, candidate ordering may flip unpredictably, promoting noise chunks over high-signal policy statements.
6. **Latency & Retry Overhead**: Multi-turn self-healing loops (query rewriting, HyDE, step-back prompting, multi-query expansion) introduce latency that must be bounded via percentile profiling ($p_{50}, p_{90}, p_{95}, p_{99}$).

To address these challenges, we built an **independent, reusable, and mathematically rigorous Advanced RAG Evaluation Framework** in `evaluation/`. The framework decouples measurement from application code, providing unified evaluation across all stages of RAG: **retrieval, reranking correlation, evidence grading, answer generation, factual faithfulness, context relevance, abstention, latency, and end-to-end pipeline benchmarking**.

---

## 2. The RAG Triad & Evaluation Dimensions

The evaluation framework evaluates RAG pipelines across the three core dimensions of the **RAG Triad** complemented by Information Retrieval and Ranking Correlation theories:

```mermaid
flowchart TD
    subgraph RAG_Triad ["The RAG Triad Architecture"]
        Q["User Query"]
        C["Retrieved Context"]
        A["Generated Answer"]

        Q -->|1. Context Relevance<br/>Signal-to-Noise Ratio| C
        C -->|2. Groundedness / Faithfulness<br/>Atomic Claim Verification| A
        Q -->|3. Answer Relevance & Correctness<br/>Semantic & Token Overlap| A
    end

    subgraph IR_And_Ranking ["IR & Ranking Correlation"]
        R1["Precision@K, Recall@K, MAP@K"]
        R2["Graded NDCG@K"]
        R3["Kendall Tau, Spearman Rho, RBO"]
    end

    subgraph Guardrails_And_Reliability ["Robustness & Reliability"]
        G1["Abstention Rate (TAR / FAR)"]
        G2["Numerical Grounding Check"]
        G3["Percentile Latency (p50, p90, p95, p99)"]
    end

    RAG_Triad --- IR_And_Ranking
    RAG_Triad --- Guardrails_And_Reliability
```

### Evaluation Dimensions:
1. **Information Retrieval Quality**: Measures whether candidate generation (Dense, BM25, Hybrid RRF) retrieves all relevant document sections and suppresses irrelevant sections.
2. **Ranking & Correlation Performance**: Measures the stability, correlation, and top-rank bias of rerankers (Cross-Encoders) relative to baseline retrievers.
3. **Evidence Grading Quality**: Evaluates the Corrective RAG (CRAG) grader's ability to classify chunks into `CORRECT`, `AMBIGUOUS`, and `INCORRECT`, and to extract verbatim supporting quotes.
4. **Answer Quality & Factual Consistency**: Measures answer correctness against gold-standard references, semantic cosine similarity, ROUGE-N/L scores, and atomic claim-level faithfulness.
5. **Context Relevance**: Quantifies the signal-to-noise ratio of retrieved context relative to the query.
6. **Abstention & Hallucination Prevention**: Verifies that the system safely abstains on out-of-domain or unanswerable questions rather than generating ungrounded facts.
7. **System Latency & Reliability**: Quantifies execution time distributions, error rates, and self-healing retry counts.

---

## 3. Mathematical Formulations & Metric Definitions

All metrics are implemented as pure mathematical functions in `evaluation/metrics.py` with zero framework lock-in.

### 3.1 Information Retrieval Metrics

Let:
- $Q$ be the set of evaluation queries.
- $R_k(q)$ be the ordered list of top-$k$ retrieved items for query $q$.
- $G(q)$ be the ground-truth set of relevant items for query $q$.
- $\text{rel}(i) \in \{0, 1\}$ be the binary relevance indicator for the item at rank $i$.

#### 1. Precision@K ($P@K$)
The fraction of top-$K$ retrieved items that are relevant:
$$P@K(q) = \frac{|R_k(q) \cap G(q)|}{K}$$

#### 2. Recall@K ($R@K$)
The proportion of all relevant items retrieved in the top-$K$:
$$R@K(q) = \frac{|R_k(q) \cap G(q)|}{|G(q)|}$$

#### 3. Hit Rate@K ($\text{Hit}@K$) / Success@K
Binary indicator of whether at least one relevant document was retrieved:
$$\text{Hit}@K(q) = \begin{cases} 1 & \text{if } |R_k(q) \cap G(q)| > 0 \\ 0 & \text{otherwise} \end{cases}$$

#### 4. Mean Reciprocal Rank (MRR)
Evaluates how high the *first* relevant document appears in the ranked list:
$$\text{RR}(q) = \frac{1}{\min \{ i : R_k(q)[i] \in G(q) \}}$$
$$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \text{RR}(q)$$

#### 5. Mean Average Precision (MAP@K)
Precision averaged across all relevant item cutoff positions up to rank $K$. For deduplicated source matching across multi-chunk documents:
$$\text{AP}@K(q) = \frac{1}{\min(|G(q)|, K)} \sum_{k=1}^K P@k(q) \cdot \text{rel}(k)$$
$$\text{MAP}@K = \frac{1}{|Q|} \sum_{q \in Q} \text{AP}@K(q)$$
*Boundary Constraint*: $\text{AP}@K \in [0.0, 1.0]$. Duplicate chunk hits from the same document source are credited once to prevent inflation.

#### 6. Graded Normalized Discounted Cumulative Gain (Graded NDCG@K)
Accounts for non-binary graded relevance scores $r_i \in \{0, 1, 2, \dots\}$:
$$\text{DCG}@K(q) = \sum_{i=1}^K \frac{2^{r_i} - 1}{\log_2(i + 1)}$$
$$\text{IDCG}@K(q) = \sum_{i=1}^{\min(K, |G(q)|)} \frac{2^{r_i^*} - 1}{\log_2(i + 1)}$$
$$\text{NDCG}@K(q) = \frac{\text{DCG}@K(q)}{\text{IDCG}@K(q)}$$
Where $r_i^*$ is the ideal sorted relevance gain vector.

#### 7. Context Recall
Sentence-level coverage of ground-truth information in the retrieved chunks:
$$\text{Context Recall}(q) = \frac{|\{ s \in \text{Sentences}(G(q)) : \exists c \in R_k(q) \text{ that entails } s \}|}{|\text{Sentences}(G(q))|}$$

---

### 3.2 Ranking & Rank Movement Correlation Metrics

When re-ranking retrieved candidates via Cross-Encoders or Reciprocal Rank Fusion, we measure how much the ranking permutes and whether relevant items are promoted.

#### 1. Pairwise Inversion Ratio
Measures the fraction of pairs whose relative order is reversed after re-ranking.
For two candidate lists $L_1$ and $L_2$ over a shared set of items $U$ of size $n$:
$$\text{Inversions} = \sum_{1 \le i < j \le n} \mathbb{I}\left( (\text{rank}_1(u_i) - \text{rank}_1(u_j)) \cdot (\text{rank}_2(u_i) - \text{rank}_2(u_j)) < 0 \right)$$
$$\text{Inversion Ratio} = \frac{\text{Inversions}}{\binom{n}{2}} = \frac{2 \cdot \text{Inversions}}{n(n - 1)}$$

#### 2. Kendall's Tau Distance ($\tau$)
Measures rank correlation based on concordant pairs ($C$) and discordant pairs ($D$):
$$\tau = \frac{C - D}{\frac{1}{2} n (n - 1)} \in [-1.0, 1.0]$$
- $\tau = 1.0$: Identical rankings.
- $\tau = 0.0$: Independent / uncorrelated rankings.
- $\tau = -1.0$: Perfectly inverted rankings.

#### 3. Spearman's Rank Correlation ($\rho$)
Computes the Pearson correlation between rank positions:
$$d_i = \text{rank}_1(u_i) - \text{rank}_2(u_i)$$
$$\rho = 1 - \frac{6 \sum_{i=1}^n d_i^2}{n(n^2 - 1)} \in [-1.0, 1.0]$$

#### 4. Rank-Biased Overlap (RBO)
Standard rank correlation metrics (Kendall's $\tau$, Spearman's $\rho$) assign equal weight to top and bottom ranks. In RAG search, differences at rank 1-3 matter vastly more than differences at rank 15-20.

We implement the extrapolated RBO metric (Webber, Moffat, & Zobel, 2010) with persistence parameter $p \in (0, 1)$:
$$A_d = \frac{|L_1[:d] \cap L_2[:d]|}{d}$$
$$\text{RBO}(L_1, L_2, p) = (1 - p) \sum_{d=1}^k p^{d-1} A_d + p^k A_k$$
Where:
- $p = 0.8$ models a user/pipeline that heavily concentrates attention on the top 3-5 results.
- Boundary: $\text{RBO} \in [0.0, 1.0]$. For identical rankings, $\text{RBO} = 1.0$.

---

### 3.3 Answer Quality & NLP Generation Metrics

#### 1. Token-Level Precision, Recall, and F1
Tokenizes predicted answer $A$ and reference $G$ into bag-of-words:
$$P_{\text{token}} = \frac{|A \cap G|}{|A|}, \quad R_{\text{token}} = \frac{|A \cap G|}{|G|}$$
$$F_1 = \frac{2 \cdot P_{\text{token}} \cdot R_{\text{token}}}{P_{\text{token}} + R_{\text{token}}}$$

#### 2. ROUGE-N (ROUGE-1 & ROUGE-2)
Measures $n$-gram overlap ($n=1$ for unigrams, $n=2$ for bigrams):
$$R_{\text{ROUGE-N}} = \frac{\sum_{g \in \text{n-grams}(G)} \min(\text{count}(g, A), \text{count}(g, G))}{\sum_{g \in \text{n-grams}(G)} \text{count}(g, G)}$$
$$P_{\text{ROUGE-N}} = \frac{\sum_{g \in \text{n-grams}(A)} \min(\text{count}(g, A), \text{count}(g, G))}{\sum_{g \in \text{n-grams}(A)} \text{count}(g, A)}$$
$$F_{\text{ROUGE-N}} = \frac{2 \cdot P \cdot R}{P + R}$$

#### 3. ROUGE-L (Longest Common Subsequence)
Evaluates sentence-level structural similarity using dynamic programming to find the Longest Common Subsequence ($\text{LCS}$):
$$R_{\text{LCS}} = \frac{\text{LCS}(A, G)}{|G|}, \quad P_{\text{LCS}} = \frac{\text{LCS}(A, G)}{|A|}$$
$$F_{\text{LCS}} = \frac{(1 + \beta^2) R_{\text{LCS}} P_{\text{LCS}}}{R_{\text{LCS}} + \beta^2 P_{\text{LCS}}}$$
(with default $\beta = 1.0$).

#### 4. Semantic Cosine Similarity
Computes the cosine angle between dense sentence embeddings of prediction and reference using `SentenceTransformer` (`all-MiniLM-L6-v2`):
$$\mathbf{u} = \text{Embed}(A), \quad \mathbf{v} = \text{Embed}(G)$$
$$\text{Sim}_{\cos}(A, G) = \max\left(0.0, \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}\right) \in [0.0, 1.0]$$

---

### 3.4 Factual Consistency, Faithfulness & Grounding

#### 1. Atomic Claim Extraction & Claim Faithfulness (RAG Triad)
Deconstructs the generated response $A$ into independent atomic propositions $\{c_1, c_2, \dots, c_m\}$ by splitting on coordinating conjunctions, clauses, and sentence boundaries.
Each claim $c_i$ is verified against the retrieved context chunks $C$:
$$\text{supported}(c_i, C) = \begin{cases} 1 & \text{if } \text{entails}(C, c_i) \text{ via keyword overlap / NLI} \\ 0 & \text{otherwise} \end{cases}$$
$$\text{Faithfulness Score}(A, C) = \frac{1}{m} \sum_{i=1}^m \text{supported}(c_i, C) \in [0.0, 1.0]$$

#### 2. Context Relevance (Signal-to-Noise Ratio)
Measures the proportion of context sentences that are actively informative for answering query $Q$:
$$\text{Context Relevance}(Q, C) = \frac{|\{ s \in \text{Sentences}(C) : \text{Relevance}(s, Q) \ge \tau \}|}{|\text{Sentences}(C)|} \in [0.0, 1.0]$$
Normalizes morphological variants via 4-character prefix stemming to handle inflections (e.g., `limited` vs. `limit`).

#### 3. Deterministic Numerical Grounding Check
In enterprise policy RAG, numerical hallucination (e.g., altering a meal cap from `INR 800` to `INR 1,200` or notice period from `30 days` to `60 days`) causes severe compliance failure.
We deterministically extract all numerical tokens, percentages, and currencies from answer $A$, filter out citation brackets (e.g., `[1]`, `[2]`), and verify that every remaining number appears in the cited supporting context:
$$\text{Numerical Grounding}(A, C) = \begin{cases} 1 & \text{if } \forall n \in \text{Numbers}(A), n \in \text{Numbers}(C) \\ 0 & \text{otherwise} \end{cases}$$

#### 4. Source Attribution Metrics
Measures citation accuracy:
$$P_{\text{attr}} = \frac{|\text{Cited} \cap \text{Expected}|}{|\text{Cited}|}, \quad R_{\text{attr}} = \frac{|\text{Cited} \cap \text{Expected}|}{|\text{Expected}|}$$
$$F_{1, \text{attr}} = \frac{2 \cdot P_{\text{attr}} \cdot R_{\text{attr}}}{P_{\text{attr}} + R_{\text{attr}}}$$

---

### 3.5 Abstention & Hallucination Prevention

When queries ask about topics absent from the knowledge base (e.g., pet leave, cryptocurrency bonuses), a reliable system must refuse to answer.

Let $N_{\text{unanswerable}}$ be the count of unsupported test cases.
$$\text{True Abstention Rate (TAR)} = \frac{\sum_{i=1}^N \mathbb{I}(\text{status}_i = \text{"abstained"})}{N_{\text{unanswerable}}}$$
$$\text{False Answer Rate (FAR)} = \frac{\sum_{i=1}^N \mathbb{I}(\text{status}_i = \text{"answered"})}{N_{\text{unanswerable}}} = 1 - \text{TAR}$$
**Safety Objective**: In an enterprise compliance setting, $\text{FAR} = 0.00\%$ and $\text{TAR} = 100.0\%$.

---

### 3.6 Latency Distributions & Self-Healing Reliability

Let $\{l_1, l_2, \dots, l_N\}$ be query execution latencies in seconds.
- Mean: $\bar{l} = \frac{1}{N}\sum l_i$
- Standard Deviation: $\sigma_l = \sqrt{\frac{1}{N}\sum (l_i - \bar{l})^2}$
- Percentiles: $p_{50}$ (median), $p_{90}$, $p_{95}$, $p_{99}$ computed via nearest-rank interpolation.

Reliability stats measure:
$$\text{Success Rate} = \frac{N_{\text{success}}}{N}, \quad \text{Retry Rate} = \frac{N_{\text{retries}}}{N}$$

---

## 4. Evaluators & Framework Architecture

The framework is organized into decoupled classes within `evaluation/evaluators.py`:

```mermaid
classDiagram
    class RetrievalEvaluator {
        +evaluate_retrieval(test_cases, top_k)
        -_evaluate_mode(mode, test_cases, top_k)
    }

    class RerankingEvaluator {
        +evaluate_reranking(test_cases, initial_k, top_k)
    }

    class EvidenceGradingEvaluator {
        +evaluate_grading(test_cases)
    }

    class AnswerEvaluator {
        +evaluate_answers(test_cases, pipeline_fn)
    }

    class AbstentionEvaluator {
        +evaluate_abstention(test_cases, pipeline_fn)
    }

    class PipelineBenchmarkEvaluator {
        +run_benchmark(variants, quick)
        -_run_dense_baseline(query)
        -_run_hybrid_baseline(query)
        -_run_reranked_baseline(query)
        -_run_self_healing_crag(query)
    }

    class SelfHealingRagEvaluator {
        +run_full_evaluation(output_path, run_all)
        +run_quick_evaluation()
        -_check_ci_gates(report)
    }

    SelfHealingRagEvaluator --> RetrievalEvaluator
    SelfHealingRagEvaluator --> RerankingEvaluator
    SelfHealingRagEvaluator --> EvidenceGradingEvaluator
    SelfHealingRagEvaluator --> AnswerEvaluator
    SelfHealingRagEvaluator --> AbstentionEvaluator
    SelfHealingRagEvaluator --> PipelineBenchmarkEvaluator
```

### Component Breakdown:

1. **`RetrievalEvaluator`**:
   - Executes `dense`, `bm25`, and `hybrid` searches simultaneously on `retrieval_dataset.json`.
   - Computes Recall@1/3/5, Precision@1/3/5, MRR, MAP@5, Graded NDCG@5, and Context Recall.
2. **`RerankingEvaluator`**:
   - Compares initial retrieved candidate lists against Cross-Encoder reranked lists.
   - Computes rank deltas, MRR gain, Kendall's Tau, Spearman's Rho, RBO, and Pairwise Inversion Ratios.
3. **`EvidenceGradingEvaluator`**:
   - Evaluates the Corrective RAG (CRAG) rule-based and LLM grader on positive, negative, and ambiguous chunks.
   - Generates a full $3 \times 3$ confusion matrix across `CORRECT`, `AMBIGUOUS`, and `INCORRECT`.
4. **`AnswerEvaluator`**:
   - Evaluates end-to-end question answering on `answer_dataset.json`.
   - Computes Correctness, Grounding, Faithfulness, Context Relevance, ROUGE-1/L, and Cosine Semantic Similarity.
5. **`AbstentionEvaluator`**:
   - Runs out-of-domain queries against `abstention_dataset.json` to verify zero hallucination.
6. **`PipelineBenchmarkEvaluator`**:
   - Runs four pipeline variants side-by-side on the identical test queries:
     1. `dense_baseline`: Standard ChromaDB dense vector search + LLM generation (no reranker, no grader, no self-healing).
     2. `hybrid_baseline`: Reciprocal Rank Fusion (Chroma + BM25) + LLM generation.
     3. `reranked_baseline`: Hybrid search + CrossEncoder reranking + LLM generation.
     4. `self_healing_crag`: Full Self-Healing Corrective RAG (Hybrid + CrossEncoder + Evidence Grader + Refiner + Self-Healing Query Reformulation + LLM Generation).
   - Computes absolute delta ($\Delta$) and relative percentage gain against the Dense Baseline.

---

## 5. Empirical Benchmark Results (Recorded Quick-Subset Runs)

All metrics below are copied verbatim from actual executions saved in [latest_results.json](file:///home/13855@nitplbang.com/Desktop/project/Self-Healing-Rag/evaluation/reports/latest_results.json) and runner logs. Full-dataset (`--all`) execution across all 14 retrieval, 10 answer, and 8 abstention cases is pending Python environment restoration (see Section 8).

### 5.1 Retrieval Evaluation (`--retrieval --quick`, 4 queries)

| Method | Recall@1 | Recall@5 | Prec@1 | Prec@5 | MRR | MAP@5 | NDCG@5 | Context Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DENSE** | 100.0% | 100.0% | 100.0% | 30.0% | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **BM25** | 100.0% | 100.0% | 100.0% | 30.0% | 1.0000 | 1.0000 | 1.0000 | 100.0% |
| **HYBRID (RRF)** | 100.0% | 100.0% | 100.0% | 30.0% | 1.0000 | 1.0000 | 1.0000 | 100.0% |

*Observation*: All three retrieval methods saturate at 100.0% Recall@1/5 and 1.0000 MRR/MAP@5/NDCG@5 on the 4-query quick subset, while Precision@5 is 30.0% because each query has fewer than 5 relevant unique chunks in the top 5. A harder query set (full dataset + adversarial/paraphrase queries) is needed to separate Dense, BM25, and Hybrid retrieval.

### 5.2 Cross-Encoder Reranking Evaluation (`--reranking --quick`, 4 queries)

| Metric | Recorded Value |
| :--- | :---: |
| MRR Before Reranking | 1.0000 |
| MRR After Reranking | 1.0000 |
| MRR Improvement Delta | +0.0000 |
| Top-1 Hit Rate Before / After | 100.00% / 100.00% |
| Mean Kendall's Tau ($\tau$) | 0.3333 |
| Mean Spearman Rank Correlation ($\rho$) | 0.8125 |
| Rank-Biased Overlap (RBO @ $p=0.8$) | 0.6366 |
| Pairwise Inversion Ratio | 33.33% |
| Rank Movement | Improved: 0 \| Unchanged: 4 \| Degraded: 0 |

### 5.3 Standalone Answer Evaluation (`--answers --quick`, 3 in-domain cases)

| Metric | Recorded Value |
| :--- | :---: |
| Answer Correctness Rate | 100.00% |
| Numerical Grounding Rate | 100.00% |
| Claim Faithfulness (RAG Triad) | 100.00% |
| Semantic Answer Similarity | 0.3861 |
| Mean Token Overlap F1 | 0.3530 |
| ROUGE-1 / ROUGE-L F1 Score | 0.3530 / 0.3530 |
| Context Relevance (Signal Ratio) | 100.00% |
| Source Attribution F1 | 1.0000 |
| Latency (Mean / Median / $p_{95}$) | 17.7503s / 23.309s / 23.417s |

### 5.4 Four-Way Pipeline Benchmark (`--benchmark --quick`: 3 answer cases + 2 abstention cases)

| Metric | Dense Baseline | Hybrid Baseline | Reranked Baseline | Self-Healing CRAG | $\Delta$ (CRAG vs. Dense) | % Change |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Correctness Rate** | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0000 | +0.0% |
| **Numerical Grounding** | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0000 | +0.0% |
| **Claim Faithfulness** | 100.0% | 100.0% | 100.0% | **100.0%** | +0.0000 | +0.0% |
| **Context Relevance** | 0.3548 | 0.3238 | 0.3599 | **1.0000** | +0.6452 | **+181.8%** |
| **Source Attribution F1** | 0.6111 | 0.6111 | 0.6111 | **1.0000** | +0.3889 | **+63.6%** |
| **Semantic Similarity** | **0.8498** | 0.8498 | 0.8498 | 0.3861 | -0.4637 | -54.6% |
| **Token Overlap F1** | **0.8385** | 0.8385 | 0.8385 | 0.3530 | -0.4855 | -57.9% |
| **ROUGE-1 / ROUGE-L F1** | **0.8385** | 0.8385 | 0.8385 | 0.3530 | -0.4855 | -57.9% |
| **Abstention Rate** (2 cases) | 0.0% | 0.0% | 0.0% | **50.0%** | +0.5000 | **+100.0%** |
| **False Answers** (2 cases) | 2 | 2 | 2 | **1** | -1.0000 | **-50.0%** |
| **Mean Latency** | 8.4730s | **4.8120s** | 6.9007s | 14.7447s | +6.2717s | +74.0% |
| **Median Latency ($p_{50}$)** | 6.1920s | **5.3810s** | 5.9120s | 13.5100s | +7.3180s | +118.2% |
| **$p_{90}$ Latency** | 12.9656s | **6.4674s** | 8.2888s | 23.6284s | +10.6628s | +82.2% |
| **$p_{95}$ Latency** | 13.8123s | **6.6032s** | 8.5859s | 24.8932s | +11.0809s | +80.2% |

### 5.5 Key Engineering Findings & Observed Limitations

1. **Major Context Precision & Attribution Gains**:
   - Because CRAG grades chunks and refines context down to verified supporting sentences, **Context Relevance jumped from 0.3548 to 1.0000 (+181.8%)** and **Source Attribution F1 jumped from 0.6111 to 1.0000 (+63.6%)** relative to the Dense Baseline.
2. **Verbosity Trade-off on Lexical/Embedding Overlap Metrics**:
   - On the 3 answer cases (`ANS-001`–`ANS-003`), Self-Healing CRAG produced terse exact answers (`"15 days."`, `"10 working days."`, `"INR 800"`), whereas baselines returned full sentences matching the reference wording (e.g., `"Expense claims must be submitted within 15 days of completing the business trip."`).
   - All CRAG answers were factually correct and 100% grounded, but their brevity penalized `token_f1` (0.3530 vs. 0.8385), `rouge_l_f1` (0.3530 vs. 0.8385), and `semantic_similarity` (0.3861 vs. 0.8498). Additionally, `ANS-003` (`"INR 800"`) yielded `claims: []` in `extract_atomic_claims`, revealing a short-fragment edge case to tighten.
3. **Abstention Gap Motivating Phase 3 Guardrails**:
   - Out of 2 out-of-domain quick-subset queries, Self-Healing CRAG abstained on 1 (`50.0%`) vs. `0.0%` for all three baselines.
   - On the relocation reimbursement allowance query, the grader accepted an unrelated hotel limit (`"Hotel expenses are limited to INR 4000 per night."`) as `CORRECT`, and although the LLM judge returned `NO` on both regeneration attempts, `query.py` returned `status: "answered_unverified"` as a low-confidence fallback — counted as a false answer.
   - Addressing this requires stricter topic/entity matching in evidence grading and configurable hard-abstention guardrails (Phase 3).
4. **Latency Overhead**:
   - Grading, verification, and retry loops increased median latency ($p_{50}$) from `6.1920s` (Dense) to `13.5100s` (CRAG), with $p_{95}$ reaching `24.8932s` when a healing retry was triggered.

---

## 6. Verification & Automated Unit Testing Suite

The evaluation library is protected by an automated unit testing suite in `evaluation/test_metrics.py`. Because `evaluation/__init__.py` lazily imports `evaluation.evaluators` via `__getattr__`, pure metric tests run with **zero heavy dependencies** (no ChromaDB, Torch, LangChain, or Ollama required).

```bash
# Run unit test suite (works on bare Python 3.10/3.11)
python3.11 evaluation/test_metrics.py -v
```

### Test Coverage (25 Unit Tests):
1. `test_recall_at_k`: Full hit, partial hit, zero hit, and top-$k$ truncation.
2. `test_precision_at_k`: Exact ratio verification and division-by-zero safety.
3. `test_hit_at_k`: Binary indicator verification.
4. `test_reciprocal_rank`: First-rank hit ($1.0$), rank-2 hit ($0.5$), not-found ($0.0$).
5. `test_average_precision_and_map`: Step-by-step precision at rank check with deduplication.
6. `test_ndcg_at_k`: Binary NDCG discounted gain calculation.
7. `test_graded_ndcg`: Multi-level relevance gain verification against ideal ordering.
8. `test_context_recall`: Sentence entailment ratio.
9. `test_rank_movement`: Rank delta, MRR difference, and transition labels (`promoted`, `dropped`, `unchanged`).
10. `test_ranking_correlations`: Pairwise inversions, Kendall's Tau, Spearman's Rho, and extrapolated RBO (Webber et al., 2010).
11. `test_classification_metrics`: Precision, recall, F1, macro averages, and confusion matrix.
12. `test_quote_validity`: Substring verification and whitespace stripping.
13. `test_contains_all_terms`: Required policy term verification.
14. `test_token_overlap_f1`: Token intersection, precision, recall, and harmonic mean.
15. `test_rouge_metrics`: ROUGE-1, ROUGE-2, and ROUGE-L LCS dynamic programming.
16. `test_cosine_similarity`: Identical vectors ($1.0$), orthogonal vectors ($0.0$), and normalized bounds.
17. `test_claim_faithfulness`: Atomic claim extraction and support verification.
18. `test_context_relevance`: Informative sentence signal-to-noise ratio.
19. `test_numerical_grounding`: Number extraction, citation bracket exclusion, and ungrounded detection.
20. `test_source_attribution`: Citation precision, recall, and F1.
21. `test_abstention_evaluation`: True Abstention Rate and False Answer Rate.
22. `test_latency_stats` & `test_reliability_stats`: Percentiles ($p_{50}, p_{90}, p_{95}, p_{99}$), error rate, retry stats.
23. `test_benchmark_deltas`: Absolute delta ($\Delta$) and relative percent gain calculations.
24. `test_extract_atomic_claims_short_numeric_answers`: Ensures terse numeric answers (e.g., `"INR 800"`, `"15 days"`) are retained and actively checked rather than vacuously scoring `1.0`.
25. `test_lazy_evaluator_import_keeps_package_lightweight` & `test_config_allow_unverified_fallback_flag`: Verifies dependency-free package loading and `Config.allow_unverified_fallback` control.

**Result**: `25 / 25` tests pass in `0.004s` on `python3.11` (verified).
**Additional Mock Verification**: `query.crag()` verified to reuse an injected `hybrid_retriever` (preventing per-query BM25 index rebuilds), abstain cleanly when `Config.allow_unverified_fallback=False`, and preserve `status="answered_unverified"` when `allow_unverified_fallback=True`.

---

## 7. Execution Guide & CLI Commands

The unified runner `evaluation/run_evaluation.py` supports modular execution, formatted console tables, CI gates, and JSON export.

### Common Execution Commands:

```bash
# 1. Run unit test suite
./selfrag/bin/python evaluation/test_metrics.py

# 2. Run fast subset evaluation (rapid iteration during development)
./selfrag/bin/python evaluation/run_evaluation.py --quick

# 3. Run individual evaluation modules
./selfrag/bin/python evaluation/run_evaluation.py --retrieval
./selfrag/bin/python evaluation/run_evaluation.py --reranking
./selfrag/bin/python evaluation/run_evaluation.py --grading
./selfrag/bin/python evaluation/run_evaluation.py --answers
./selfrag/bin/python evaluation/run_evaluation.py --abstention

# 4. Run 4-way comparative benchmark (Dense vs Hybrid vs Reranked vs CRAG)
./selfrag/bin/python evaluation/run_evaluation.py --benchmark --quick

# 5. Run full end-to-end evaluation with CI/CD regression gating
./selfrag/bin/python evaluation/run_evaluation.py --all --ci
```

### Command-Line Arguments:

| Argument | Description |
| :--- | :--- |
| `--all` | Execute all evaluators (Retrieval, Reranking, Grading, Answers, Abstention). |
| `--retrieval` | Run RetrievalEvaluator comparing Dense, BM25, and Hybrid RRF. |
| `--reranking` | Run RerankingEvaluator with Kendall Tau, Spearman Rho, RBO, and Inversion Ratios. |
| `--grading` | Run EvidenceGradingEvaluator with $3 \times 3$ confusion matrix. |
| `--answers` | Run AnswerEvaluator measuring Correctness, Grounding, Faithfulness, ROUGE, and Cosine Sim. |
| `--abstention` | Run AbstentionEvaluator measuring True Abstention Rate on unanswerable queries. |
| `--benchmark` / `--compare` | Run 4-way side-by-side benchmark comparing pipeline variants with delta calculations. |
| `--quick` | Run with reduced test cases for rapid iteration. |
| `--ci` | CI mode: exits with non-zero status code if performance drops below defined regression thresholds. |
| `--output <path>` | Custom destination path for JSON results export (defaults to `evaluation/reports/latest_results.json`). |

### CI/CD Quality Gates:

When executed with `--ci`, the runner checks strict regression thresholds:
1. `Hybrid Recall@5 >= 0.85`: Ensures candidate generation maintains high recall.
2. `Reranked MRR >= 0.80`: Ensures relevant documents appear in the top positions.
3. `Evidence Grading Accuracy >= 0.80`: Verifies CRAG classifier reliability.
4. `Answer Correctness >= 0.80`: Verifies factual answers against gold references.
5. `Abstention Rate >= 0.80`: Ensures safe refusal on out-of-domain queries.

If any metric breaches the threshold, the runner issues an alert and terminates with exit code `1`.

---

## 8. Current Status & Open Items

- **Priority 1 Completed (Code & Pure-Python Tests)**:
  - Pinned exact verified package versions in `requirements.txt` (including previously missing `langchain-core`, `langchain-ollama`, `pysqlite3-binary`, `pandas`, `Pillow`, `pydantic`, `pydantic-settings`).
  - Converted `evaluation/__init__.py` to lazy evaluator imports (`__getattr__`) so pure metric tests require zero heavy dependencies.
  - Fixed `extract_atomic_claims()` in `evaluation/metrics.py` so short numeric answers (`"INR 800"`) are verified instead of vacuously returning `faithfulness_score = 1.0`.
  - Fixed per-query BM25 rebuild in `query.py` by adding optional `hybrid_retriever=None` parameter to `crag()` and wiring cached instances through `query.py`, `AnswerEvaluator`, `AbstentionEvaluator`, `SelfHealingRagEvaluator`, and `PipelineBenchmarkEvaluator`.
  - Added `Config.allow_unverified_fallback: bool = True` to `app/retrieval/crag_types.py` so strict/compliance callers can enforce hard abstention.
  - Completed Phase 2 code migrations: `app/retrieval/grader.py` (LCEL JSON grader preserving deterministic rules & verbatim quote check) and `app/retrieval/langchain_adapters.py` (`to_langchain_documents`, `from_langchain_documents`, `HybridLangChainRetriever`, `SelfHealingCRAGRunnable`).
  - Verified: `25 / 25` unit tests pass (`evaluation/test_metrics.py`), `query.crag()` mock control-flow checks pass, and `py_compile` passes across all 11 touched/created Python modules.
- **Pending Host Environment Step (Live LLM + ChromaDB Execution)**:
  - On this host, `selfrag/bin/python` symlinks to missing `/home/rakshitha/.pyenv/versions/3.10.13/bin/python`, and `python3.11` lacks `ensurepip`/`distutils` (`python3.11-venv`). Once installed (`sudo apt install python3.11-venv` or restoring Python 3.10), run:
    ```bash
    python3.11 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python evaluation/run_evaluation.py --all --ci
    ```
  - Then update Section 5 with the full 14-retrieval / 10-answer / 8-abstention dataset results and run live smoke checks on `app/retrieval/healer.py`, `app/retrieval/grader.py`, and `app/retrieval/langchain_adapters.py`.
