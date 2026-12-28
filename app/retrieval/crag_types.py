
from dataclasses import dataclass
from enum import Enum


class Verdict(str, Enum):
    CORRECT = "CORRECT"
    AMBIGUOUS = "AMBIGUOUS"
    INCORRECT = "INCORRECT"


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    rerank_score: float
    verdict: Verdict | None = None
    evidence: str = ""


@dataclass
class Config:
    low_score_cutoff: float = -2.0
    max_heal_attempts: int = 3
    retrieval_k: int = 5
    rerank_k: int = 3
    refine_keep: int = 4
    allow_unverified_fallback: bool = True
    enable_guardrails: bool = True
    redact_pii: bool = True
