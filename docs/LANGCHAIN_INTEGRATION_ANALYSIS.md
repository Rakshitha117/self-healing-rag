# Architecture Review & Strategic LangChain Integration Plan

---

## 1. Executive Summary & Integration Philosophy

The goal of this architectural review is to evaluate the Self-Healing Corrective RAG (CRAG) system component-by-component and determine where the integration of **LangChain** introduces tangible technical value, and where **custom implementations must be preserved**.

### Guiding Principles:
1. **Value-Driven Adoption**: Only integrate LangChain components where they provide tangible improvements in maintainability, prompt composability, streaming, or ecosystem interoperability.
2. **Preserve Self-Healing CRAG Core**: The corrective logic (evidence grading, verbatim quote verification, deterministic numerical grounding, abstention, and iterative self-healing) is our core intellectual property and architectural differentiator. It must remain intact and fully deterministic.
3. **No Unnecessary Abstractions / Bloat**: Avoid wrapping simple, fast, deterministic Python functions (e.g., regex quote extraction or custom BM25 tokenization) in heavyweight abstractions.
4. **Strict Backward Compatibility**: Ensure that existing functions (`crag()`, `generate_answer()`, `HybridRetriever`, `VectorStore`) continue to operate without breaking existing callers, CLI tools, or evaluation scripts.
5. **Measurable Verification**: Every migration must be validated against the 22-metric evaluation framework to prove zero performance degradation.

---

## 2. Component-by-Component Architectural Audit

Below is a detailed analysis of all 10 system components, assessing the current implementation, LangChain alternatives, technical benefits, trade-offs, and final architectural decisions.

```mermaid
flowchart TD
    subgraph Custom_Core ["Retained Custom Implementations (High Control & Determinism)"]
        C1["Document Loaders (Specialized PDF OCR Fallback)"]
        C2["VectorStore SQLite / Chroma Client Management"]
        C3["Hybrid RRF Search & Custom In-Memory BM25 Index"]
        C4["CrossEncoder Reranker (ms-marco Direct Scoring)"]
        C5["Rule-Based Pre-Grader & Verbatim Quote Verification"]
        C6["Refiner (Deterministic Fact & Quote Extraction)"]
        C7["Master CRAG Self-Healing Orchestration Loop"]
    end

    subgraph LangChain_Integrations ["Selective LangChain Upgrades (Composability & Standards)"]
        L1["RecursiveCharacterTextSplitter (Chunking)"]
        L2["ChatOllama + ChatPromptTemplate + StrOutputParser (Generation Chain)"]
        L3["LCEL Self-Healing Chains (HyDE, Step-Back, Decompose, Keywords)"]
        L4["JsonOutputParser + Pydantic Schema (LLM Grader Fallback)"]
        L5["LangChain BaseRetriever Adapter (Ecosystem Interop)"]
    end

    Custom_Core <--> LangChain_Integrations
```

---

### Detailed Analysis Matrix:

| Component | Current Implementation | LangChain Alternative | Decision | Technical Rationale & Trade-Offs |
| :--- | :--- | :--- | :---: | :--- |
| **1. Document Loaders** (`app/ingestion/loader.py`) | Custom readers (`load_txt`, `load_pdf`, `load_docx`, `load_xlsx`, `load_csv`) using `pymupdf` with 2× rasterized Tesseract OCR fallback and `%PDF-` signature validation. | `langchain_community.document_loaders` (`PyPDFLoader`, `Docx2txtLoader`, `CSVLoader`, etc.) | **RETAIN CUSTOM** *(with Document format adapter)* | **Trade-off**: Standard LangChain PDF loaders fail on scanned enterprise PDFs unless complex external system daemons are installed. Our custom loader has proven, battle-tested OCR fallback and strict magic-byte validation. We will simply add a helper to export to LangChain `Document` objects. |
| **2. Document Chunking** (`app/ingestion/chunker.py`) | `RecursiveCharacterTextSplitter` from `langchain_text_splitters` (`chunk_size=500`, `chunk_overlap=100`). | Native LangChain Splitter | **RETAIN (Already LangChain)** | Already utilizing LangChain's industry-standard splitter with optimized boundary separators (`\n\n`, `\n`, `. `, ` `). |
| **3. Vector Storage** (`app/retrieval/vector_store.py`) | Direct `chromadb.PersistentClient` + `SentenceTransformer("all-MiniLM-L6-v2")`. Explicit `pysqlite3` monkey-patching. | `langchain_chroma.Chroma` with `HuggingFaceEmbeddings` | **RETAIN CUSTOM** *(Provide `BaseRetriever` adapter)* | **Trade-off**: Direct Chroma client gives precise control over SQLite compatibility (`sys.modules["sqlite3"] = pysqlite3`), collection lifecycle, deterministic ID hashing (`source_chunk`), and avoids duplicate initialization overhead. We will provide a clean LangChain `BaseRetriever` wrapper for LCEL compatibility. |
| **4. Hybrid Search** (`app/retrieval/hybrid_search.py`) | Custom `HybridRetriever` combining Chroma dense search with `rank_bm25.BM25Okapi` via Reciprocal Rank Fusion ($k=60$). | `langchain.retrievers.EnsembleRetriever` | **RETAIN CUSTOM** *(Expose LangChain Interface)* | **Trade-off**: `EnsembleRetriever` expects separate child retrievers and re-scores on every query. Our custom implementation maintains an indexed in-memory BM25 model mapped to Chroma chunk metadata with custom score normalization. Wrapping it as a LangChain `BaseRetriever` gives the best of both worlds. |
| **5. Cross-Encoder Reranker** (`app/retrieval/reranker.py`) | Direct `sentence_transformers.CrossEncoder("ms-marco-MiniLM-L-6-v2")`. | `ContextualCompressionRetriever` with `CrossEncoderReranker` | **RETAIN CUSTOM** *(Expose DocumentCompressor adapter)* | **Trade-off**: Calling `model.predict(pairs)` directly is lean, fast, and avoids extra abstraction layers during hot-path reranking. |
| **6. Answer Generation** (`app/generation/llm.py`) | Raw `ollama.chat()` call with Python f-string prompt formatting. | `ChatOllama` + `ChatPromptTemplate` + `StrOutputParser` via LCEL (`prompt \| llm \| parser`) | **MIGRATE TO LANGCHAIN LCEL** | **Benefits**: Eliminates brittle manual string formatting; provides declarative role separation (`system` vs `user`); supports token streaming (`.stream()`), asynchronous execution (`.ainvoke()`), and unified model configuration. |
| **7. Self-Healing Strategies** (`app/retrieval/healer.py`) | 4 functions (`keywords`, `hyde`, `decompose`, `step_back`) using raw `ollama.chat()`. | Individual modular LCEL chains (`prompt \| llm \| StrOutputParser()`) | **MIGRATE TO LANGCHAIN LCEL** | **Benefits**: Each reformulation strategy is cleanly encapsulated as an LCEL chain with clear system prompts, declarative templates, and zero boilerplate. |
| **8. Evidence Grader** (`app/retrieval/grader.py`) | Two-stage: Fast rule-based heuristics (stop words, category boundaries) + LLM JSON grading + verbatim quote verification. | Full LangChain agent or chain | **HYBRID: KEEP RULES & QUOTE CHECK; UPGRADE LLM TO LCEL + JSON PARSER** | **Benefits & Trade-offs**: Rule-based grading is instantaneous and costs $0$. Verbatim quote verification guarantees against hallucinated evidence. The LLM grading branch will be upgraded to use `ChatPromptTemplate` and `JsonOutputParser` to eliminate malformed JSON errors from the LLM. |
| **9. Fact Refiner** (`app/retrieval/refiner.py`) | 29-line pure Python regex sentence extractor verifying quote containment. | Custom / None | **RETAIN CUSTOM** | Pure deterministic Python running in $< 1\text{ms}$. Replacing this with an LLM chain would add unnecessary latency and cost. |
| **10. Master CRAG Orchestrator** (`query.py`) | Custom stateful control loop managing attempts, retries, fallbacks, and abstention. | LangGraph or complex custom graph | **RETAIN CUSTOM CORE** *(Provide LCEL Runnable Entrypoint)* | **Trade-off**: The existing loop in `query.py` is transparent, easy to debug, well-tested, and achieves 100% precision on our evaluation benchmarks. Rather than rewriting it into an opaque LangGraph graph, we keep the core orchestrator and expose a LangChain `Runnable` interface for external pipelines. |

---

## 3. Step-by-Step Implementation Strategy

We will implement the LangChain integration incrementally in five controlled steps:

### Step 1: Upgrade Generation Layer (`app/generation/llm.py`)
- Replace raw `ollama.chat()` with `ChatOllama`, `ChatPromptTemplate`, and `StrOutputParser`.
- Add streaming capability (`generate_answer_stream`) alongside standard `generate_answer`.
- Maintain identical function signature and return type for 100% backward compatibility.

### Step 2: Upgrade Self-Healing Strategies (`app/retrieval/healer.py`)
- Convert `keywords`, `hyde`, `decompose`, and `step_back` into compiled LCEL chains.
- Add structured query output parsing.
- Maintain backward-compatible strategy signatures (`strategies_for(verdict)`).

### Step 3: Upgrade LLM Evidence Grader (`app/retrieval/grader.py`)
- Keep high-performance rule-based pre-grader and verbatim substring quote verification.
- Upgrade the LLM fallback branch to use `ChatPromptTemplate` and `JsonOutputParser`.
- Eliminates regex JSON extraction workarounds.

### Step 4: Create LangChain Interoperability Adapters
- Build `app/retrieval/langchain_adapters.py`:
  - `LangChainRetrieverAdapter`: Wraps `HybridRetriever` into a standard LangChain `BaseRetriever`.
  - `to_langchain_documents()` / `from_langchain_documents()`: Seamless format conversion.
  - `SelfHealingCRAGRunnable`: Exposes the entire Self-Healing CRAG pipeline as a standard LangChain `Runnable` (`RunnableSerializable`).

### Step 5: Verification & Benchmark Regression Testing
- Run `evaluation/test_metrics.py` (verify metric functions).
- Run `evaluation/run_evaluation.py --answers --quick` (verify answer generation).
- Run `evaluation/run_evaluation.py --grading --quick` (verify grader).
- Run `evaluation/run_evaluation.py --benchmark --quick` to verify that no regressions occur.

---

## 4. Implementation Status

| Step | Files | Status |
| :--- | :--- | :--- |
| Step 1: Generation Layer | `app/generation/llm.py` | **Implemented & Verified** (LCEL `ChatPromptTemplate \| ChatOllama \| StrOutputParser` + `generate_answer_stream()`). |
| Step 2: Self-Healing Strategies | `app/retrieval/healer.py` | **Implemented** (`keywords`, `hyde`, `decompose`, `step_back` migrated to LCEL; `py_compile` passed; live Ollama smoke test pending venv restoration). |
| Step 3: Evidence Grader | `app/retrieval/grader.py` | **Implemented** (`get_grader_chain()` uses `ChatPromptTemplate \| ChatOllama(format="json") \| JsonOutputParser`; deterministic pre-grader, category mismatch check, and verbatim quote check retained verbatim; `py_compile` passed; live smoke test pending venv restoration). |
| Step 4: Interoperability Adapters | `app/retrieval/langchain_adapters.py` | **Implemented** (`to_langchain_documents`, `from_langchain_documents`, `HybridLangChainRetriever`, `SelfHealingCRAGRunnable`; `py_compile` passed; live smoke test pending venv restoration). |
| Step 5: Full Regression Suite | `evaluation/run_evaluation.py --all --ci` | **Pending** Python 3.10/3.11 venv restoration (`python3.11-venv`). Pure-Python `evaluation/test_metrics.py` (`25/25`) and mocked `query.crag()` control-flow checks passed. |

