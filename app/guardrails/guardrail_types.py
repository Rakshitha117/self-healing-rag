"""Data models for the Self-Healing RAG Guardrails layer."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List


class GuardrailAction(str, Enum):
    """Outcome action produced by a guardrail stage."""

    ALLOW = "ALLOW"
    SANITIZE = "SANITIZE"
    BLOCK = "BLOCK"
    ABSTAIN = "ABSTAIN"


@dataclass
class GuardrailResult:
    """Generic result returned by an individual guardrail check."""

    action: GuardrailAction
    passed: bool
    reasons: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action.value,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "flags": list(self.flags),
            "metadata": dict(self.metadata),
        }


@dataclass
class InputGuardResult(GuardrailResult):
    """Outcome of input validation, injection defense, and PII checks."""

    sanitized_query: str = ""
    pii_detected: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data["sanitized_query"] = self.sanitized_query
        data["pii_detected"] = dict(self.pii_detected)
        return data


@dataclass
class ContextGuardResult(GuardrailResult):
    """Outcome of chunk sanitization and topic/source validation."""

    sanitized_text: str = ""
    removed_lines: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data["sanitized_text"] = self.sanitized_text
        data["removed_lines"] = self.removed_lines
        return data


@dataclass
class OutputGuardResult(GuardrailResult):
    """Outcome of answer grounding, citation, and leak verification."""

    verified_answer: str = ""
    unsupported_numbers: List[str] = field(default_factory=list)
    invalid_sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data["verified_answer"] = self.verified_answer
        data["unsupported_numbers"] = list(self.unsupported_numbers)
        data["invalid_sources"] = list(self.invalid_sources)
        return data
