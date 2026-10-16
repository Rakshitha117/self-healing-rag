
import logging
import re
import ollama

from app.retrieval.vector_store import VectorStore
from app.retrieval.reranker import Reranker
from app.retrieval.crag_types import Chunk, Config, Verdict
from app.retrieval.grader import grade_chunk, aggregate
from app.retrieval.refiner import refine
from app.retrieval.healer import strategies_for
from app.generation.llm import generate_answer


MODEL_NAME = "llama3.2"
# logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")
log = logging.getLogger("crag")


def _retrieve(vector_store, queries, top_k):
    documents, metadatas, seen = [], [], set()

    for query in queries:
        results = vector_store.search(query, top_k=top_k)
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        for i, document in enumerate(docs):
            metadata = metas[i] if i < len(metas) and metas[i] else {}
            source = metadata.get("source", metadata.get("file_name", "unknown"))
            key = (source, document)

            if key not in seen:
                documents.append(document)
                metadatas.append(metadata)
                seen.add(key)

    return documents, metadatas


def _to_chunks(reranked):
    chunks = []

    for item in reranked:
        # Expected Reranker output: {"document": ..., "metadata": ..., "score": ...}
        text = item.get("document", item.get("text", ""))
        metadata = item.get("metadata") or {}
        source = metadata.get("source", metadata.get("file_name", "unknown"))
        score = float(item.get("score", item.get("rerank_score", 0.0)))
        chunk_id = str(metadata.get("id", f"{source}:{hash(text)}"))

        chunks.append(Chunk(
            id=chunk_id,
            text=text,
            source=source,
            rerank_score=score,
        ))

    return chunks


def _verify_answer(question, facts, answer):
    if not facts or not answer:
        return False

    context = "\n".join(f"[{i + 1}] {text}" for i, (text, _) in enumerate(facts))
    prompt = f"""Verify the answer against the supplied evidence.

Question: {question}

Evidence:
{context}

Answer:
{answer}

Reply YES only if the answer directly answers the question and every factual
claim is supported by the evidence. Otherwise reply NO.
Reply with YES or NO only."""

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        result = response["message"]["content"].strip().upper()
        return result == "YES" or result.startswith("YES\n")
    except Exception as exc:
        log.warning("Answer verification failed: %s", exc)
        return False


def crag(question, vector_store, reranker, cfg=None):
    cfg = cfg or Config()
    queries = [question]

    for attempt in range(cfg.max_heal_attempts + 1):
        log.info("Attempt %d/%d | queries=%s",
                 attempt + 1, cfg.max_heal_attempts + 1, queries)

        documents, metadatas = _retrieve(
            vector_store, queries, cfg.retrieval_k
        )

        if not documents:
            chunks = []
        else:
            reranked = reranker.rerank(
                question, documents, metadatas, top_k=cfg.rerank_k
            )
            chunks = _to_chunks(reranked)

        for chunk in chunks:
            grade_chunk(question, chunk, cfg)
            log.info(
                "source=%s score=%.3f verdict=%s evidence=%r",
                chunk.source, chunk.rerank_score,
                chunk.verdict.value, chunk.evidence[:100],
            )

        verdict = aggregate(chunks)
        log.info("Aggregate verdict: %s", verdict.value)

        if verdict == Verdict.CORRECT:
            approved = [c for c in chunks if c.verdict == Verdict.CORRECT]
            facts = refine(approved, keep=cfg.refine_keep)

            if not facts:
                log.warning("Correct chunks had no usable refined evidence.")
            else:
                context = "\n".join(
                    f"[{i + 1}] {text} (source: {source})"
                    for i, (text, source) in enumerate(facts)
                )

                answer = generate_answer(question, context)

                if _verify_answer(question, facts, answer):
                    return {
                        "answer": answer,
                        "status": "answered",
                        "sources": sorted({source for _, source in facts}),
                    }

                log.warning("Generated answer failed evidence verification.")

        if attempt == cfg.max_heal_attempts:
            break

        strategy_options = strategies_for(verdict.value)
        strategy_name, strategy_fn = strategy_options[
            attempt % len(strategy_options)
        ]

        try:
            queries = strategy_fn(question)
        except Exception as exc:
            log.warning("Healing strategy %s failed: %s", strategy_name, exc)
            queries = [question]

        log.info("Healing strategy=%s | new_queries=%s",
                 strategy_name, queries)

    return {
        "answer": "I couldn't find sufficient verified information in the available documents.",
        "status": "abstained",
        "sources": [],
    }


if __name__ == "__main__":
    vector_store = VectorStore()
    reranker = Reranker()
    config = Config(
        low_score_cutoff=-2.0,
        max_heal_attempts=3,
        retrieval_k=5,
        rerank_k=3,
        refine_keep=4,
    )

    question = input("Enter your question: ").strip()

    if question:
        result = crag(question, vector_store, reranker, config)
        print("\nSTATUS:", result["status"])
        print("\nANSWER:\n", result["answer"])
        print("\nSOURCES:", result["sources"])
