
import re
import logging

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.retrieval.crag_types import Chunk, Config, Verdict

log = logging.getLogger("crag.grader")

MODEL_NAME = "llama3.2"

PROMPT = """You are an evidence grader for an enterprise RAG system.

Question:
{question}

Retrieved chunk:
\"\"\"
{chunk}
\"\"\"

Choose exactly one label:

CORRECT:
The chunk directly contains evidence that answers the specific question.

AMBIGUOUS:
The chunk is related to the same policy or topic but does not establish
the specific answer.

INCORRECT:
The chunk is unrelated to the question and provides no useful evidence.

Rules:
- A different expense category is not direct evidence.
- Do not confuse claim submission deadlines with processing times.
- Do not confuse annual leave with sick leave.
- Do not confuse a general policy requirement with a specific deadline.
- A high degree of word overlap does not prove that evidence is sufficient.
- If the chunk directly answers the question, use CORRECT.
- Copy one exact complete sentence from the chunk as evidence_quote
  when the label is CORRECT.
- For AMBIGUOUS or INCORRECT, use an empty evidence_quote.
- Never invent facts or quotes.

Return JSON only:
{{"label":"CORRECT|AMBIGUOUS|INCORRECT",
  "evidence_quote":"exact sentence or empty string"}}
"""


# Common words that add little value to topic matching.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "do", "does", "did", "have", "has", "had", "to", "of", "for",
    "in", "on", "at", "by", "from", "with", "and", "or", "can",
    "could", "would", "should", "what", "when", "where", "which",
    "who", "how", "many", "much", "their", "they", "this", "that",
    "it", "within", "maximum", "minimum", "per", "each", "every",
    "employee", "employees"
}


WORD_FORMS = {
    "claims": "claim",
    "expenses": "expense",
    "submitted": "submit",
    "submitting": "submit",
    "submits": "submit",
    "required": "require",
    "requires": "require",
    "processing": "process",
    "processed": "process",
    "processes": "process",
    "limited": "limit",
    "limits": "limit",
    "days": "day",
    "working": "work",
    "certificates": "certificate",
    "exceeds": "exceed",
}


# Categories that must not be treated as interchangeable.
CATEGORY_GROUPS = {
    "meal": {"meal", "meals", "food", "dining"},
    "hotel": {"hotel", "hotels", "accommodation", "lodging"},
    "travel": {"travel", "transport", "transportation"},
    "sick_leave": {"sick leave", "sick", "illness"},
    "annual_leave": {"annual leave", "vacation", "earned leave"},
    "medical_certificate": {"medical certificate"},
    "expense_claim": {"expense claim", "reimbursement claim"},
}


def _normalize(text):
    """Normalize whitespace and case for quote verification."""
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _words(text):
    """Extract normalized meaningful words (ignoring PII redaction tokens)."""
    cleaned = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", text or "")
    words = re.findall(r"[a-z]+|\d+", cleaned.casefold())

    normalized = []

    for word in words:
        word = WORD_FORMS.get(word, word)

        if word not in STOP_WORDS and len(word) > 1:
            normalized.append(word)

    return set(normalized)


def _sentences(text):
    """Split text into approximate sentences."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or "")
        if sentence.strip()
    ]


def _contains_category(text, terms):
    """
    Match category terms with basic word boundaries.
    Supports multiword terms such as 'sick leave'.
    """
    for term in terms:
        pattern = r"\b" + re.escape(term) + r"\b"

        if re.search(pattern, text, flags=re.IGNORECASE):
            return True

    return False


def _has_category_mismatch(question, context):
    """
    Return True when the question and chunk clearly refer to
    different categories.

    This is a conservative guardrail, not a general semantic classifier.
    """

    q = (question or "").casefold()
    text = (context or "").casefold()

    # Category pairs that must remain distinct.
    incompatible_pairs = [
        ("meal", "hotel"),
        ("meal", "travel"),
        ("hotel", "travel"),
        ("sick_leave", "annual_leave"),
    ]

    for first, second in incompatible_pairs:
        first_terms = CATEGORY_GROUPS[first]
        second_terms = CATEGORY_GROUPS[second]

        q_first = _contains_category(q, first_terms)
        q_second = _contains_category(q, second_terms)

        text_first = _contains_category(text, first_terms)
        text_second = _contains_category(text, second_terms)

        if q_first and text_second and not text_first:
            return True

        if q_second and text_first and not text_second:
            return True

    return False


def _find_direct_evidence(question, context):
    """
    Look for straightforward direct evidence.

    This check only accepts a sentence when:
    1. The question and sentence share enough meaningful terms.
    2. There is no obvious category mismatch.
    3. The sentence contains a value or a policy action relevant
       to the question.

    Complex questions fall back to the LLM grader.
    """

    if not question or not context:
        return ""

    if _has_category_mismatch(question, context):
        return ""

    question_words = _words(question)

    if not question_words:
        return ""

    # Questions asking for a number usually require numerical evidence.
    asks_for_number = bool(
        re.search(
            r"\b(how many|how much|what is the .*limit|"
            r"what is the .*deadline|how long|within how many)\b",
            question.casefold(),
        )
    )

    best_sentence = ""
    best_coverage = 0.0

    for sentence in _sentences(context):
        sentence_words = _words(sentence)

        if not sentence_words:
            continue

        matched = question_words & sentence_words
        coverage = len(matched) / len(question_words)

        if coverage < 0.75:
            continue

        # Do not automatically accept a numeric question when the
        # candidate sentence contains no number.
        if asks_for_number and not re.search(r"\d+", sentence):
            continue

        # Keep the best matching sentence.
        if coverage > best_coverage:
            best_coverage = coverage
            best_sentence = sentence

    return best_sentence


def get_grader_prompt() -> ChatPromptTemplate:
    """Return the structured ChatPromptTemplate for LLM evidence grading."""
    return ChatPromptTemplate.from_messages([("human", PROMPT)])


def _get_grader_llm(model_name: str = MODEL_NAME) -> ChatOllama:
    """Return a deterministic JSON-mode ChatOllama model."""
    return ChatOllama(
        model=model_name,
        temperature=0,
        format="json",
    )


def get_grader_chain(model_name: str = MODEL_NAME):
    """Compose the LCEL JSON grader chain: Prompt | ChatOllama | JsonOutputParser."""
    return get_grader_prompt() | _get_grader_llm(model_name) | JsonOutputParser()


def _ask_judge(question, context):
    """Compatibility helper returning the raw JSON string from the LLM judge."""
    chain = get_grader_prompt() | _get_grader_llm(MODEL_NAME) | StrOutputParser()
    return chain.invoke({"question": question, "chunk": context})


def grade_chunk(question, chunk, cfg):
    """
    Grade one retrieved chunk.

    CORRECT:
        The chunk directly supports the answer.

    AMBIGUOUS:
        The chunk is related but insufficient, or the grader is uncertain.

    INCORRECT:
        The chunk is unrelated or below the configured score cutoff.
    """

    # Reset prior results so regrading cannot reuse stale evidence.
    chunk.verdict = None
    chunk.evidence = ""

    # Cheap rejection for chunks with very low reranker scores.
    # This cutoff must be calibrated on real retrieval examples.
    if chunk.rerank_score < cfg.low_score_cutoff:
        chunk.verdict = Verdict.INCORRECT
        return chunk

    # First try the conservative direct-evidence check.
    direct_evidence = _find_direct_evidence(
        question,
        chunk.text,
    )

    if direct_evidence:
        chunk.verdict = Verdict.CORRECT
        chunk.evidence = direct_evidence

        log.info(
            "Direct evidence accepted: source=%s",
            chunk.source,
        )

        return chunk

    # Use the LLM via LCEL + JsonOutputParser for semantic cases not covered by rules.
    try:
        result = get_grader_chain().invoke(
            {"question": question, "chunk": chunk.text}
        )

        if not isinstance(result, dict):
            raise ValueError("Grader response must be a JSON object")

        label_text = str(result.get("label", "")).strip().upper()
        quote = result.get("evidence_quote", "")

        if not isinstance(quote, str):
            raise ValueError("evidence_quote must be a string")

        label = Verdict(label_text)
        quote = quote.strip()

    except Exception as exc:
        log.warning(
            "Grader failed for source=%s: %s",
            chunk.source,
            exc,
        )

        # Fail conservatively instead of accepting uncertain evidence.
        chunk.verdict = Verdict.AMBIGUOUS
        chunk.evidence = ""
        return chunk

    # A CORRECT label must include a nonempty quote found in the chunk.
    if label == Verdict.CORRECT:
        if not quote or _normalize(quote) not in _normalize(chunk.text):
            log.warning(
                "Invalid evidence quote: source=%s",
                chunk.source,
            )

            label = Verdict.AMBIGUOUS
            quote = ""

    chunk.verdict = label
    chunk.evidence = quote if label == Verdict.CORRECT else ""

    return chunk


def aggregate(chunks):
    """Combine chunk verdicts into one retrieval verdict."""
    verdicts = {chunk.verdict for chunk in chunks}

    if Verdict.CORRECT in verdicts:
        return Verdict.CORRECT

    if Verdict.AMBIGUOUS in verdicts:
        return Verdict.AMBIGUOUS

    return Verdict.INCORRECT


def grade_relevance(question, context):
    """Compatibility wrapper for existing standalone tests."""
    chunk = Chunk(
        id="test",
        text=context,
        source="test",
        rerank_score=0.0,
    )

    result = grade_chunk(question, chunk, Config())

    return (
        "RELEVANT"
        if result.verdict == Verdict.CORRECT
        else "NOT_RELEVANT"
    )
