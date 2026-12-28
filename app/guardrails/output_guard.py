"""Output guardrails: grounding, citation integrity, and system-prompt leak checks."""

import re
from typing import Iterable, List, Optional, Sequence, Tuple

from app.guardrails.guardrail_types import GuardrailAction, OutputGuardResult

# Markers that should never leak from internal prompts into end-user answers.
SYSTEM_LEAK_MARKERS: List[str] = [
    "strict operational rules",
    "you are an enterprise knowledge assistant",
    "evidence_quote",
    "reply yes if the answer responds to the question",
    "system prompt:",
]

ABSTENTION_PREFIX = (
    "I couldn't find sufficient verified information in the available documents."
)


def check_numerical_grounding(answer: str, evidence_texts: Sequence[str]) -> Tuple[bool, List[str]]:
    """Verify every number in the answer appears in supporting evidence.

    Citation brackets like ``[1]`` are ignored.
    """
    evidence = " ".join(evidence_texts)
    cleaned = re.sub(r"\[\d+\]", "", answer or "")
    answer_nums = re.findall(r"\d+(?:\.\d+)?", cleaned)
    if not answer_nums:
        return True, []

    unsupported = [num for num in answer_nums if num not in evidence]
    return len(unsupported) == 0, unsupported


def check_citation_integrity(
    cited_sources: Iterable[str],
    allowed_sources: Iterable[str],
) -> Tuple[bool, List[str]]:
    """Ensure every returned source citation belongs to the verified source set."""
    allowed = {s.strip() for s in allowed_sources if s and s.strip()}
    invalid = [
        s for s in cited_sources if s and s.strip() and s.strip() not in allowed
    ]
    return len(invalid) == 0, invalid


def detect_system_leak(answer: str) -> List[str]:
    """Detect internal prompt text leaking into the generated response."""
    lowered = (answer or "").casefold()
    return [marker for marker in SYSTEM_LEAK_MARKERS if marker in lowered]


def build_abstention_response(reason: Optional[str] = None) -> str:
    """Return a consistent, auditable abstention message."""
    if reason:
        return f"{ABSTENTION_PREFIX} Reason: {reason}"
    return ABSTENTION_PREFIX


def validate_output(
    answer: str,
    evidence_texts: Sequence[str],
    *,
    cited_sources: Optional[Iterable[str]] = None,
    allowed_sources: Optional[Iterable[str]] = None,
    max_output_length: int = 4000,
) -> OutputGuardResult:
    """Validate generated answer grounding, citations, length, and prompt-leak safety."""
    text = (answer or "").strip()
    flags: List[str] = []
    reasons: List[str] = []

    if not text:
        return OutputGuardResult(
            action=GuardrailAction.ABSTAIN,
            passed=False,
            reasons=["Generated answer was empty."],
            flags=["empty_output"],
            verified_answer=build_abstention_response("No verifiable answer could be produced."),
        )

    if len(text) > max_output_length:
        flags.append("output_too_long")
        reasons.append(f"Generated answer exceeded {max_output_length} characters.")

    leaks = detect_system_leak(text)
    if leaks:
        return OutputGuardResult(
            action=GuardrailAction.BLOCK,
            passed=False,
            reasons=["Generated answer contained internal system prompt markers."],
            flags=["system_prompt_leak"],
            verified_answer=build_abstention_response("Response failed internal safety validation."),
            metadata={"matched_markers": leaks},
        )

    numbers_ok, unsupported_nums = check_numerical_grounding(text, evidence_texts)
    if not numbers_ok:
        flags.append("unsupported_numbers")
        reasons.append(
            f"Answer contains numbers not found in verified evidence: {unsupported_nums}."
        )

    invalid_sources: List[str] = []
    citations_ok = True
    if cited_sources is not None and allowed_sources is not None:
        citations_ok, invalid_sources = check_citation_integrity(
            cited_sources, allowed_sources
        )
        if not citations_ok:
            flags.append("invalid_citation")
            reasons.append(
                f"Answer cites sources not present in verified evidence: {invalid_sources}."
            )

    if not numbers_ok or not citations_ok:
        return OutputGuardResult(
            action=GuardrailAction.ABSTAIN,
            passed=False,
            reasons=reasons,
            flags=flags,
            verified_answer=build_abstention_response(
                "Response failed factual grounding or source citation validation."
            ),
            unsupported_numbers=unsupported_nums,
            invalid_sources=invalid_sources,
        )

    return OutputGuardResult(
        action=GuardrailAction.ALLOW,
        passed=True,
        reasons=reasons,
        flags=flags,
        verified_answer=text,
    )
