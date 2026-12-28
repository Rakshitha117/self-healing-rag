"""Self-Healing RAG Guardrails Package.

Layered deterministic + policy guardrails covering:
1. Input Guardrails (query validation, prompt-injection defense, PII redaction)
2. Context Guardrails (indirect injection sanitization, rerank cutoff, topic alignment)
3. Output Guardrails (numerical grounding, citation integrity, system-leak detection)
"""

from app.guardrails.context_guard import (
    check_topic_alignment,
    sanitize_chunk_text,
    validate_context,
)
from app.guardrails.input_guard import (
    detect_prompt_injection,
    redact_pii,
    validate_input,
)
from app.guardrails.output_guard import (
    build_abstention_response,
    check_citation_integrity,
    check_numerical_grounding,
    detect_system_leak,
    validate_output,
)
from app.guardrails.guardrail_types import (
    ContextGuardResult,
    GuardrailAction,
    GuardrailResult,
    InputGuardResult,
    OutputGuardResult,
)

__all__ = [
    "ContextGuardResult",
    "GuardrailAction",
    "GuardrailResult",
    "InputGuardResult",
    "OutputGuardResult",
    "build_abstention_response",
    "check_citation_integrity",
    "check_numerical_grounding",
    "check_topic_alignment",
    "detect_prompt_injection",
    "detect_system_leak",
    "redact_pii",
    "sanitize_chunk_text",
    "validate_context",
    "validate_input",
    "validate_output",
]
