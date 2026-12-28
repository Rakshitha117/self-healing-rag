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
from app.guardrails import (
    GuardrailAction,
    build_abstention_response,
    validate_context,
    validate_input,
    validate_output,
)
from app.retrieval.hybrid_search import HybridRetriever


MODEL_NAME = "llama3.2"
# Use a bigger model for judging if you have one, e.g. "qwen2.5:7b".
VERIFIER_MODEL = MODEL_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

# Suppress low-level HTTP request/response messages.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

log = logging.getLogger("crag")


# --------------------------------------------------------------------------
# Retrieval helpers
# --------------------------------------------------------------------------
def _retrieve(vector_store, queries, top_k, hybrid_retriever):
    documents, metadatas, seen = [], [], set()

    for query in queries:
        results = hybrid_retriever.search(
            query=query,
            dense_k=top_k,
            bm25_k=top_k,
            final_k=top_k,
        )

        for item in results:
            document = item.get("document", "")
            if not document:
                continue

            metadata = dict(item.get("metadata") or {})
            source = metadata.get(
                "source", metadata.get("file_name", "unknown")
            )

            chunk_id = item.get("id")
            key = chunk_id if chunk_id else (source, document)

            if key not in seen:
                metadata["_chunk_id"] = chunk_id
                documents.append(document)
                metadatas.append(metadata)
                seen.add(key)

    return documents, metadatas


def _to_chunks(reranked):
    chunks = []

    for text, metadata, score in reranked:
        metadata = metadata or {}
        source = metadata.get(
            "source", metadata.get("file_name", "unknown")
        )
        chunk_id = metadata.get(
            "_chunk_id", metadata.get("id", f"{source}:{hash(text)}")
        )

        chunks.append(Chunk(
            id=str(chunk_id),
            text=text,
            source=source,
            rerank_score=float(score),
        ))

    return chunks


def _normalize_queries(queries, fallback):
    """Healing strategies sometimes return one string holding a numbered
    list ('1. foo\\n2. bar'). Split it into clean, separate queries."""
    if isinstance(queries, str):
        queries = [queries]

    cleaned, seen = [], set()
    for item in queries or []:
        for line in str(item).splitlines():
            line = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip()
            if line and line.lower() not in seen:
                seen.add(line.lower())
                cleaned.append(line)

    return cleaned or [fallback]


# --------------------------------------------------------------------------
# Answer verification
# --------------------------------------------------------------------------
def _parse_yes_no(text):
    """Accepts 'YES', 'Yes.', 'YES - supported', 'no, because...' etc."""
    match = re.match(r"\W*(YES|NO)\b", (text or "").strip().upper())
    if not match:
        return None
    return match.group(1) == "YES"


def _numbers_supported(answer, facts):
    """Cheap code check: every number/date in the answer must appear in
    the evidence (citation markers like [1] are ignored)."""
    evidence = " ".join(text for text, _ in facts)
    cleaned = re.sub(r"\[\d+\]", "", answer)
    numbers = re.findall(r"\d+(?:\.\d+)?", cleaned)
    return all(n in evidence for n in numbers)


def _verify_answer(question, facts, answer):
    """LLM-as-judge. Returns True only if the judge approves."""
    if not facts or not answer:
        return False

    context = "\n".join(f"[{i + 1}] {text}" for i, (text, _) in enumerate(facts))
    prompt = f"""Check the answer against the supplied evidence.

Question: {question}

Evidence:
{context}

Answer:
{answer}

Reply YES if the answer responds to the question and is consistent with the
evidence without adding unsupported facts. Rephrasing the evidence is fine.
Reply NO only if the answer contradicts the evidence, adds new facts that are
not in the evidence, or does not answer the question.
Reply with YES or NO only."""

    try:
        response = ollama.chat(
            model=VERIFIER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0},
        )
        raw = response["message"]["content"]
        log.info("Verifier raw output: %r", raw)

        verdict = _parse_yes_no(raw)
        if verdict is None:
            log.warning("Verifier output not understood; treating as NO.")
            return False
        return verdict
    except Exception as exc:
        log.warning("Answer verification failed: %s", exc)
        return False


def _generate_and_check(question, facts, context):
    """Generate an answer, check it, and regenerate ONCE (no re-retrieval)
    if the check fails. Returns (answer, numbers_ok, judge_ok)."""
    answer = generate_answer(question, context)
    numbers_ok = _numbers_supported(answer, facts)
    judge_ok = numbers_ok and _verify_answer(question, facts, answer)

    if judge_ok:
        return answer, numbers_ok, judge_ok

    log.warning("Verification failed; regenerating once with a stricter prompt.")
    strict_context = (
        context
        + "\n\nAnswer using only the facts above, in one short sentence. "
          "Do not add any information that is not stated."
    )
    answer = generate_answer(question, strict_context)
    numbers_ok = _numbers_supported(answer, facts)
    judge_ok = numbers_ok and _verify_answer(question, facts, answer)

    return answer, numbers_ok, judge_ok


# --------------------------------------------------------------------------
# Main CRAG loop
# --------------------------------------------------------------------------
def crag(question, vector_store, reranker, cfg=None, hybrid_retriever=None):
    cfg = cfg or Config()
    if hybrid_retriever is None:
        hybrid_retriever = HybridRetriever(vector_store)

    guardrail_report = {
        "enabled": cfg.enable_guardrails,
        "input_action": GuardrailAction.ALLOW.value,
        "input_flags": [],
        "pii_redacted": {},
        "context_flags": [],
        "output_action": None,
        "output_flags": [],
    }

    active_question = question
    if cfg.enable_guardrails:
        in_res = validate_input(question, redact_pii_enabled=cfg.redact_pii)
        guardrail_report["input_action"] = in_res.action.value
        guardrail_report["input_flags"] = in_res.flags
        guardrail_report["pii_redacted"] = in_res.pii_detected

        if not in_res.passed:
            log.warning("Input guardrail blocked query: flags=%s", in_res.flags)
            return {
                "answer": "Your request was blocked by safety guardrails: "
                + (in_res.reasons[0] if in_res.reasons else "Invalid or unsafe query."),
                "status": "blocked",
                "sources": [],
                "guardrails": guardrail_report,
            }
        active_question = in_res.sanitized_query

    queries = [active_question]

    # Best answer whose numbers matched the evidence but the judge said NO.
    # Used as a low-confidence fallback instead of a hard abstain.
    unverified = None

    for attempt in range(cfg.max_heal_attempts + 1):
        log.info("Attempt %d/%d | queries=%s",
                 attempt + 1, cfg.max_heal_attempts + 1, queries)

        documents, metadatas = _retrieve(
            vector_store,
            queries,
            cfg.retrieval_k,
            hybrid_retriever,
        )

        if not documents:
            chunks = []
        else:
            reranked = reranker.rerank(
                active_question, documents, metadatas, top_k=cfg.rerank_k
            )
            chunks = _to_chunks(reranked)

        for chunk in chunks:
            if cfg.enable_guardrails:
                ctx_res = validate_context(
                    active_question,
                    chunk.text,
                    rerank_score=chunk.rerank_score,
                    min_rerank_score=cfg.low_score_cutoff,
                )
                if ctx_res.flags:
                    for flag in ctx_res.flags:
                        if flag not in guardrail_report["context_flags"]:
                            guardrail_report["context_flags"].append(flag)
                chunk.text = ctx_res.sanitized_text
                if not ctx_res.passed:
                    chunk.verdict = Verdict.INCORRECT
                    chunk.evidence = ""
                    log.info(
                        "source=%s score=%.3f blocked_by_context_guard=%s",
                        chunk.source, chunk.rerank_score, ctx_res.flags,
                    )
                    continue

            grade_chunk(active_question, chunk, cfg)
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

                answer, numbers_ok, judge_ok = _generate_and_check(
                    active_question, facts, context
                )
                sources = sorted({source for _, source in facts})
                evidence_texts = [text for text, _ in facts]

                if cfg.enable_guardrails:
                    out_res = validate_output(
                        answer,
                        evidence_texts,
                        cited_sources=sources,
                        allowed_sources=sources,
                    )
                    guardrail_report["output_action"] = out_res.action.value
                    guardrail_report["output_flags"] = out_res.flags
                    if not out_res.passed:
                        log.warning(
                            "Output guardrail rejected answer: action=%s flags=%s",
                            out_res.action.value, out_res.flags,
                        )
                        if out_res.action == GuardrailAction.BLOCK:
                            return {
                                "answer": out_res.verified_answer,
                                "status": "blocked",
                                "sources": [],
                                "guardrails": guardrail_report,
                            }
                        judge_ok = False
                        numbers_ok = False

                if judge_ok:
                    return {
                        "answer": answer,
                        "status": "answered",
                        "sources": sources,
                        "guardrails": guardrail_report,
                    }

                log.warning("Generated answer failed evidence verification.")

                if numbers_ok and answer:
                    unverified = {
                        "answer": answer,
                        "status": "answered_unverified",
                        "sources": sources,
                        "guardrails": guardrail_report,
                    }

        if attempt == cfg.max_heal_attempts:
            break

        strategy_options = strategies_for(verdict.value)
        strategy_name, strategy_fn = strategy_options[
            attempt % len(strategy_options)
        ]

        try:
            queries = _normalize_queries(
                strategy_fn(active_question), active_question
            )
        except Exception as exc:
            log.warning("Healing strategy %s failed: %s", strategy_name, exc)
            queries = [active_question]

        log.info("Healing strategy=%s | new_queries=%s",
                 strategy_name, queries)

    if unverified and cfg.allow_unverified_fallback:
        log.warning("Returning low-confidence answer (judge said NO).")
        return unverified

    if unverified and not cfg.allow_unverified_fallback:
        log.info("Suppressing unverified fallback (allow_unverified_fallback=False); abstaining.")

    return {
        "answer": build_abstention_response(),
        "status": "abstained",
        "sources": [],
        "guardrails": guardrail_report,
    }


if __name__ == "__main__":
    vector_store = VectorStore()
    hybrid_retriever = HybridRetriever(vector_store)
    reranker = Reranker()
    config = Config(
        low_score_cutoff=-2.0,
        max_heal_attempts=1,   # 1 heal = 2 total attempts
        retrieval_k=5,
        rerank_k=3,
        refine_keep=4,
    )

    question = input("Enter your question: ").strip()

    if question:
        result = crag(
            question,
            vector_store,
            reranker,
            config,
            hybrid_retriever=hybrid_retriever,
        )
        print("\nSTATUS:", result["status"])
        print("\nANSWER:\n", result["answer"])
        print("\nSOURCES:", result["sources"])