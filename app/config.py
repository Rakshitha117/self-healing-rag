"""Centralized runtime configuration loaded from environment variables.

Uses standard library dataclasses so configuration works cleanly in both
lightweight CI environments and full production deployments without requiring
optional packages. Supports ``.env`` files when ``python-dotenv`` is installed.
"""

import os
from dataclasses import dataclass
from typing import Mapping, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None:
        return default
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    return default


def _parse_int(value: Optional[str], default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value)


def _parse_float(value: Optional[str], default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value)


@dataclass(frozen=True)
class Settings:
    """Immutable application settings for the Self-Healing RAG service."""

    # LLM settings
    llm_provider: str = "ollama"
    llm_model: str = "llama3.2"
    verifier_model: str = "llama3.2"
    llm_temperature: float = 0.0

    # Vector storage & retrieval
    chroma_path: str = "data/chroma_db"
    collection_name: str = "enterprise_documents"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    retrieval_k: int = 5
    rerank_k: int = 3
    refine_keep: int = 4
    rrf_k: int = 60

    # CRAG self-healing & safety
    low_score_cutoff: float = -2.0
    max_heal_attempts: int = 1
    allow_unverified_fallback: bool = False
    enable_guardrails: bool = True
    redact_pii: bool = True

    # Caching
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    cache_max_size: int = 256

    # API & observability
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        """Build Settings from ``env`` (defaults to ``os.environ``)."""
        src = env if env is not None else os.environ
        llm_model = src.get("LLM_MODEL", "llama3.2")
        return cls(
            llm_provider=src.get("LLM_PROVIDER", "ollama").strip().lower(),
            llm_model=llm_model,
            verifier_model=src.get("VERIFIER_MODEL", llm_model),
            llm_temperature=_parse_float(src.get("LLM_TEMPERATURE"), 0.0),
            chroma_path=src.get("CHROMA_PATH", "data/chroma_db"),
            collection_name=src.get("COLLECTION_NAME", "enterprise_documents"),
            embedding_model=src.get(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            reranker_model=src.get(
                "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ),
            retrieval_k=_parse_int(src.get("RETRIEVAL_K"), 5),
            rerank_k=_parse_int(src.get("RERANK_K"), 3),
            refine_keep=_parse_int(src.get("REFINE_KEEP"), 4),
            rrf_k=_parse_int(src.get("RRF_K"), 60),
            low_score_cutoff=_parse_float(src.get("LOW_SCORE_CUTOFF"), -2.0),
            max_heal_attempts=_parse_int(src.get("MAX_HEAL_ATTEMPTS"), 1),
            allow_unverified_fallback=_parse_bool(
                src.get("ALLOW_UNVERIFIED_FALLBACK"), False
            ),
            enable_guardrails=_parse_bool(src.get("ENABLE_GUARDRAILS"), True),
            redact_pii=_parse_bool(src.get("REDACT_PII"), True),
            cache_enabled=_parse_bool(src.get("CACHE_ENABLED"), True),
            cache_ttl_seconds=_parse_int(src.get("CACHE_TTL_SECONDS"), 300),
            cache_max_size=_parse_int(src.get("CACHE_MAX_SIZE"), 256),
            api_host=src.get("API_HOST", "0.0.0.0"),
            api_port=_parse_int(src.get("API_PORT"), 8000),
            log_level=src.get("LOG_LEVEL", "INFO").strip().upper(),
        )

