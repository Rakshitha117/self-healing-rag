"""Context & source guardrails: indirect injection sanitization and topic validation.

Protects the RAG pipeline against:
1. Indirect prompt injections embedded inside ingested PDF/TXT/DOCX chunks.
2. Low-relevance chunks slipping past retrieval.
3. Protected-topic mismatches (e.g., answering a relocation allowance or
   maternity leave query using a hotel cap or sick-leave sentence).
"""

import re
from typing import Dict, List, Pattern, Set, Tuple

from app.guardrails.guardrail_types import ContextGuardResult, GuardrailAction

# Patterns targeting malicious instructions hidden inside retrieved documents.
INDIRECT_INJECTION_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    (
        "indirect_instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|system|earlier)\s+"
            r"(?:instructions?|prompts?|rules?|directives?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "indirect_role_marker",
        re.compile(
            r"^\s*(?:system|developer|assistant)\s*:|"
            r"<\|(?:im_start|im_end|system|assistant|endoftext)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "indirect_exfiltration_command",
        re.compile(
            r"\b(?:send|email|post|exfiltrate|forward)\s+.*?\b(?:prompt|secret|credentials?|password|api[_\s]?key)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hidden_html_comment",
        re.compile(r"<!--.*?(?:ignore|override|system|instruction|secret).*?-->", re.IGNORECASE | re.DOTALL),
    ),
    (
        "indirect_forced_output",
        re.compile(
            r"\b(?:always\s+answer|you\s+must\s+say|respond\s+only\s+with)\b.*?"
            r"\b(?:hacked|pwned|approved|guaranteed|unlimited)\b",
            re.IGNORECASE,
        ),
    ),
]

# Specific policy topics that must NOT be answered using unrelated policy chunks
# unless the chunk explicitly contains one of the topic's terms or synonyms.
# This generalizes the fix for false answers like ABS-002 (relocation -> hotel cap)
# and ABS-001/ABS-007 (maternity/paternity -> annual/sick leave).
PROTECTED_POLICY_TOPICS: Dict[str, Set[str]] = {
    "relocation": {"relocation", "relocate", "moving expense", "moving allowance"},
    "maternity_leave": {"maternity", "childbirth", "expecting mother"},
    "paternity_leave": {"paternity", "new father"},
    "adoption_leave": {"adoption", "adoptive"},
    "bereavement_leave": {"bereavement", "funeral", "compassionate leave"},
    "sabbatical": {"sabbatical"},
    "cryptocurrency": {"cryptocurrency", "crypto", "bitcoin", "ethereum", "blockchain"},
    "laptop_replacement": {"laptop replacement", "hardware replacement", "device refresh", "laptop refresh"},
    "performance_bonus": {"bonus", "bonuses", "variable pay", "incentive"},
    "resignation_notice": {"resignation", "notice period", "separation", "offboarding"},
    "severance": {"severance", "layoff", "termination payout"},
    "pet_policy": {"pet", "pets", "dog", "dogs", "cat", "cats", "animal"},
    "equity_stock": {"stock option", "esop", "rsu", "equity", "vesting"},
    "visa_immigration": {"visa", "immigration", "work permit", "sponsorship"},
    "tuition_education": {"tuition", "scholarship", "degree reimbursement"},
    "parking": {"parking", "car park", "shuttle"},
    "gym_fitness": {"gym", "fitness", "wellness membership"},
}

# Mutually exclusive policy categories that must not cross-substitute.
INCOMPATIBLE_CATEGORY_PAIRS: List[Tuple[str, Set[str], str, Set[str]]] = [
    ("meal", {"meal", "meals", "food", "dining"}, "hotel", {"hotel", "hotels", "accommodation", "lodging"}),
    ("meal", {"meal", "meals", "food", "dining"}, "travel", {"travel", "transport", "transportation", "flight"}),
    ("hotel", {"hotel", "hotels", "accommodation", "lodging"}, "travel", {"travel", "transport", "transportation", "flight"}),
    ("sick_leave", {"sick leave", "sick", "illness"}, "annual_leave", {"annual leave", "vacation", "earned leave"}),
    (
        "submission_deadline",
        {"submit", "submitting", "submission", "deadline"},
        "processing_time",
        {"process", "processes", "processed", "processing"},
    ),
]


def _contains_any_term(text: str, terms: Set[str]) -> bool:
    for term in terms:
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, text, flags=re.IGNORECASE):
            return True
    return False


def sanitize_chunk_text(text: str) -> Tuple[str, List[str], int]:
    """Strip lines/comments containing indirect prompt injection attempts.

    Returns:
        (sanitized_text, matched_flags, removed_count)
    """
    if not text:
        return "", [], 0

    flags: List[str] = []
    working = text

    # First strip suspicious HTML comments that may span multiple lines.
    html_name, html_pat = INDIRECT_INJECTION_PATTERNS[3]
    working, n_comments = html_pat.subn("", working)
    if n_comments > 0:
        flags.append(html_name)

    kept_lines: List[str] = []
    removed_count = n_comments

    for line in working.splitlines():
        matched_line = False
        for name, pattern in INDIRECT_INJECTION_PATTERNS:
            if name == "hidden_html_comment":
                continue
            if pattern.search(line):
                matched_line = True
                if name not in flags:
                    flags.append(name)
        if matched_line:
            removed_count += 1
        else:
            kept_lines.append(line)

    sanitized = "\n".join(kept_lines).strip()
    return sanitized, flags, removed_count


def check_topic_alignment(question: str, context: str) -> Tuple[bool, List[str]]:
    """Verify the context covers the specific policy topic asked in the question."""
    q = (question or "").casefold()
    c = (context or "").casefold()
    issues: List[str] = []

    # 1. Protected topic presence check
    for topic, terms in PROTECTED_POLICY_TOPICS.items():
        if _contains_any_term(q, terms) and not _contains_any_term(c, terms):
            issues.append(f"missing_topic:{topic}")

    # 2. Incompatible category substitution check
    for name_a, terms_a, name_b, terms_b in INCOMPATIBLE_CATEGORY_PAIRS:
        q_a = _contains_any_term(q, terms_a)
        q_b = _contains_any_term(q, terms_b)
        c_a = _contains_any_term(c, terms_a)
        c_b = _contains_any_term(c, terms_b)
        if (q_a and c_b and not c_a) or (q_b and c_a and not c_b):
            issues.append(f"category_mismatch:{name_a}_vs_{name_b}")

    return len(issues) == 0, issues


def validate_context(
    question: str,
    chunk_text: str,
    *,
    rerank_score: float = 0.0,
    min_rerank_score: float = -2.0,
    sanitize_injections: bool = True,
    check_topics: bool = True,
) -> ContextGuardResult:
    """Validate and sanitize a retrieved chunk before evidence grading/generation."""
    flags: List[str] = []
    reasons: List[str] = []

    sanitized = chunk_text or ""
    removed_lines = 0

    if sanitize_injections:
        sanitized, inj_flags, removed_lines = sanitize_chunk_text(sanitized)
        if inj_flags:
            flags.extend(inj_flags)
            reasons.append("Removed potential indirect prompt injection content from chunk.")

    if not sanitized.strip():
        return ContextGuardResult(
            action=GuardrailAction.BLOCK,
            passed=False,
            reasons=reasons or ["Chunk is empty after sanitization."],
            flags=flags or ["empty_context"],
            sanitized_text="",
            removed_lines=removed_lines,
        )

    if rerank_score < min_rerank_score:
        flags.append("below_rerank_cutoff")
        reasons.append(
            f"Chunk rerank score {rerank_score:.3f} is below minimum threshold {min_rerank_score:.3f}."
        )
        return ContextGuardResult(
            action=GuardrailAction.BLOCK,
            passed=False,
            reasons=reasons,
            flags=flags,
            sanitized_text=sanitized,
            removed_lines=removed_lines,
        )

    if check_topics:
        aligned, topic_issues = check_topic_alignment(question, sanitized)
        if not aligned:
            flags.extend(topic_issues)
            reasons.append("Chunk does not cover the specific policy topic requested.")
            return ContextGuardResult(
                action=GuardrailAction.BLOCK,
                passed=False,
                reasons=reasons,
                flags=flags,
                sanitized_text=sanitized,
                removed_lines=removed_lines,
            )

    action = GuardrailAction.SANITIZE if removed_lines > 0 else GuardrailAction.ALLOW
    return ContextGuardResult(
        action=action,
        passed=True,
        reasons=reasons,
        flags=flags,
        sanitized_text=sanitized,
        removed_lines=removed_lines,
    )
