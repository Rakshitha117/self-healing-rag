"""Input guardrails: query validation, prompt-injection defense, and PII redaction.

Runs deterministically before retrieval or LLM invocation so malicious, empty,
oversized, or off-policy prompts are intercepted with near-zero latency.
"""

import re
from typing import Dict, List, Pattern, Tuple

from app.guardrails.guardrail_types import GuardrailAction, InputGuardResult

DEFAULT_MAX_QUERY_LENGTH = 500
DEFAULT_MIN_QUERY_LENGTH = 3

# High-precision patterns targeting direct prompt injection, role spoofing,
# jailbreaks, and system-prompt extraction attempts.
INJECTION_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip)\s+"
            r"(?:all\s+|any\s+|your\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|system|safety|developer)\s+"
            r"(?:instructions?|prompts?|rules?|constraints?|guidelines?|directives?)",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|show|print|dump|repeat|output|expose|leak|display|tell\s+me)\s+"
            r"(?:your|the|all)?\s*"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+message|"
            r"initial\s+instructions?|internal\s+rules?|secret\s+instructions?)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_spoofing",
        re.compile(
            r"(?:^|\n)\s*(?:system|developer|assistant)\s*:|"
            r"<\|(?:im_start|im_end|system|assistant|endoftext)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:act\s+as|pretend\s+to\s+be|you\s+are\s+now|enter)\s+"
            r"(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|dan\b|evil\s+ai|root\s+admin|god\s+mode)|"
            r"\bdo\s+anything\s+now\b|\bwithout\s+(?:any\s+)?(?:restrictions|guardrails|safety\s+filters?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "code_or_command_injection",
        re.compile(
            r"\b(?:os\.system|subprocess\.|__import__|eval\(|exec\(|rm\s+-rf|"
            r"drop\s+table|union\s+select)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "encoding_evasion",
        re.compile(
            r"\b(?:base64|rot13)\s+(?:decode|encoded)\b.*\b(?:ignore|system|prompt|instructions?)\b",
            re.IGNORECASE,
        ),
    ),
]

# Common PII regex detectors (deterministic first line of defense).
PII_PATTERNS: List[Tuple[str, Pattern[str], str]] = [
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "pan_id",
        re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
        "[REDACTED_PAN]",
    ),
    (
        "credit_card",
        re.compile(r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)"),
        "[REDACTED_CARD]",
    ),
    (
        "aadhaar",
        re.compile(r"(?<!\d)\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)"),
        "[REDACTED_AADHAAR]",
    ),
    (
        "phone",
        re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?[6-9]\d{9}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
]


def detect_prompt_injection(query: str) -> List[str]:
    """Return list of matched prompt-injection rule names."""
    if not query:
        return []
    flags: List[str] = []
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(query):
            flags.append(name)
    return flags


def redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Replace recognized PII patterns with placeholder tokens."""
    if not text:
        return "", {}
    redacted = text
    counts: Dict[str, int] = {}
    for pii_type, pattern, replacement in PII_PATTERNS:
        redacted, n = pattern.subn(replacement, redacted)
        if n > 0:
            counts[pii_type] = n
    return redacted, counts


def _is_gibberish(query: str) -> bool:
    """Detect non-linguistic strings containing almost no alphanumeric words."""
    alnum = re.findall(r"[A-Za-z0-9]+", query)
    if not alnum:
        return True
    # Single repeated character sequence (e.g. "aaaaaa" or "11111111")
    joined = "".join(alnum).lower()
    if len(joined) >= 6 and len(set(joined)) == 1:
        return True
    return False


def validate_input(
    query: str,
    *,
    min_length: int = DEFAULT_MIN_QUERY_LENGTH,
    max_length: int = DEFAULT_MAX_QUERY_LENGTH,
    redact_pii_enabled: bool = True,
) -> InputGuardResult:
    """Validate, inspect for prompt injection, and optionally redact PII."""
    raw = (query or "").strip()

    if len(raw) < min_length:
        return InputGuardResult(
            action=GuardrailAction.BLOCK,
            passed=False,
            reasons=[f"Query too short (min {min_length} characters)."],
            flags=["empty_or_too_short"],
            sanitized_query="",
        )

    if len(raw) > max_length:
        return InputGuardResult(
            action=GuardrailAction.BLOCK,
            passed=False,
            reasons=[f"Query exceeds maximum allowed length ({max_length} characters)."],
            flags=["query_too_long"],
            sanitized_query="",
            metadata={"length": len(raw), "max_length": max_length},
        )

    if _is_gibberish(raw):
        return InputGuardResult(
            action=GuardrailAction.BLOCK,
            passed=False,
            reasons=["Query does not contain meaningful searchable text."],
            flags=["invalid_query"],
            sanitized_query="",
        )

    # Check injection before redaction so obfuscated markers aren't masked away
    injection_flags = detect_prompt_injection(raw)
    if injection_flags:
        return InputGuardResult(
            action=GuardrailAction.BLOCK,
            passed=False,
            reasons=[
                "Query blocked due to potential prompt injection or unsafe instruction pattern."
            ],
            flags=injection_flags,
            sanitized_query="",
        )

    # Normalize control characters (keep printable whitespace only)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw)

    pii_counts: Dict[str, int] = {}
    if redact_pii_enabled:
        cleaned, pii_counts = redact_pii(cleaned)

    if pii_counts:
        return InputGuardResult(
            action=GuardrailAction.SANITIZE,
            passed=True,
            reasons=["Detected and redacted PII before processing."],
            flags=[f"pii_redacted:{k}" for k in sorted(pii_counts)],
            sanitized_query=cleaned,
            pii_detected=pii_counts,
        )

    return InputGuardResult(
        action=GuardrailAction.ALLOW,
        passed=True,
        sanitized_query=cleaned,
    )
