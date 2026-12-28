"""Metrics library for Self-Healing RAG evaluation.

Provides pure mathematical and statistical evaluation functions for:
- Retrieval: Recall@K, Precision@K, Hit@K, MRR, NDCG@K
- Reranking: Before/after rank improvement and MRR gain
- Evidence Grading: Classification accuracy, macro/per-class precision, recall, F1, confusion matrix
- Answer Quality: Substring presence, token F1, correctness
- Grounding: Numerical claim verification, evidence coverage
- Source Attribution: Precision, recall, and F1 of citations
- Abstention: True/false abstention rates, hallucination rejection
- Performance: Mean, min, max, std dev, and percentiles (p50, p90, p95, p99)
- Reliability: Error rates, success rates, retry distributions
"""

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


# -----------------------------------------------------------------------------
# Normalization Utilities
# -----------------------------------------------------------------------------

def normalize_text(text: Optional[str]) -> str:
    """Normalize text for consistent comparison (casefold + clean whitespace)."""
    if not text:
        return ""
    return " ".join(text.casefold().split())


def tokenize(text: Optional[str]) -> List[str]:
    """Tokenize text into lowercase alphanumeric words."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.casefold())


# -----------------------------------------------------------------------------
# Retrieval Metrics
# -----------------------------------------------------------------------------

def recall_at_k(
    retrieved: Sequence[Any],
    relevant: Union[Set[Any], Sequence[Any]],
    k: Optional[int] = None,
) -> float:
    """Calculate Recall@K: fraction of relevant items retrieved in top-K."""
    rel_set = set(relevant)
    if not rel_set:
        return 1.0 if not retrieved else 0.0

    cutoff = len(retrieved) if k is None else min(k, len(retrieved))
    ret_set = set(retrieved[:cutoff])
    hits = len(ret_set & rel_set)
    return round(hits / len(rel_set), 4)


def precision_at_k(
    retrieved: Sequence[Any],
    relevant: Union[Set[Any], Sequence[Any]],
    k: Optional[int] = None,
) -> float:
    """Calculate Precision@K: fraction of top-K retrieved items that are relevant."""
    cutoff = len(retrieved) if k is None else min(k, len(retrieved))
    if cutoff == 0:
        return 0.0

    rel_set = set(relevant)
    ret_slice = retrieved[:cutoff]
    hits = sum(1 for item in ret_slice if item in rel_set)
    return round(hits / cutoff, 4)


def hit_at_k(
    retrieved: Sequence[Any],
    relevant: Union[Set[Any], Sequence[Any]],
    k: Optional[int] = None,
) -> float:
    """Calculate Hit@K (Success@K): 1.0 if at least one relevant item is in top-K."""
    rel_set = set(relevant)
    if not rel_set:
        return 0.0

    cutoff = len(retrieved) if k is None else min(k, len(retrieved))
    ret_set = set(retrieved[:cutoff])
    return 1.0 if bool(ret_set & rel_set) else 0.0


def reciprocal_rank(
    retrieved: Sequence[Any],
    relevant: Union[Set[Any], Sequence[Any]],
    k: Optional[int] = None,
) -> float:
    """Calculate Reciprocal Rank (1/rank) for the first relevant item in top-K."""
    rel_set = set(relevant)
    if not rel_set:
        return 0.0

    cutoff = len(retrieved) if k is None else min(k, len(retrieved))
    for rank_idx, item in enumerate(retrieved[:cutoff], start=1):
        if item in rel_set:
            return round(1.0 / rank_idx, 4)
    return 0.0


def mean_reciprocal_rank(rr_scores: Sequence[float]) -> float:
    """Calculate Mean Reciprocal Rank (MRR) across a list of RR scores."""
    if not rr_scores:
        return 0.0
    return round(sum(rr_scores) / len(rr_scores), 4)


def ndcg_at_k(
    retrieved: Sequence[Any],
    relevant: Union[Set[Any], Sequence[Any]],
    k: Optional[int] = None,
) -> float:
    """Calculate binary Normalized Discounted Cumulative Gain (NDCG@K)."""
    rel_set = set(relevant)
    if not rel_set:
        return 0.0

    cutoff = len(retrieved) if k is None else min(k, len(retrieved))
    if cutoff == 0:
        return 0.0

    seen_hits: Set[Any] = set()
    dcg = 0.0
    for idx, item in enumerate(retrieved[:cutoff]):
        if item in rel_set and item not in seen_hits:
            seen_hits.add(item)
            dcg += 1.0 / math.log2(idx + 2)

    # Ideal DCG with all relevant items placed at top
    ideal_hits = min(len(rel_set), cutoff)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))

    if idcg == 0.0:
        return 0.0
    return round(min(1.0, dcg / idcg), 4)


def average_precision_at_k(
    retrieved: Sequence[Any],
    relevant: Union[Set[Any], Sequence[Any]],
    k: Optional[int] = None,
) -> float:
    """Calculate Average Precision at K (AP@K).

    AP@K = (1 / min(|Rel|, K)) * sum_{i=1}^K (Precision@i * Indicator(item_i in Rel))
    """
    rel_set = set(relevant)
    if not rel_set:
        return 1.0 if not retrieved else 0.0

    cutoff = len(retrieved) if k is None else min(k, len(retrieved))
    if cutoff == 0:
        return 0.0

    hits = 0
    sum_precisions = 0.0
    seen_hits: Set[Any] = set()

    for idx, item in enumerate(retrieved[:cutoff], start=1):
        if item in rel_set and item not in seen_hits:
            seen_hits.add(item)
            hits += 1
            sum_precisions += hits / idx

    denominator = min(len(rel_set), cutoff)
    if denominator == 0:
        return 0.0
    ap = sum_precisions / denominator
    return round(min(1.0, max(0.0, ap)), 4)


def mean_average_precision(ap_scores: Sequence[float]) -> float:
    """Calculate Mean Average Precision (MAP) across query AP scores."""
    if not ap_scores:
        return 0.0
    return round(sum(ap_scores) / len(ap_scores), 4)


def graded_ndcg_at_k(
    retrieved: Sequence[Any],
    relevance_map: Dict[Any, float],
    k: Optional[int] = None,
) -> float:
    """Calculate Graded Normalized Discounted Cumulative Gain (Graded NDCG@K).

    Supports continuous or multi-level integer relevance scores (e.g. 0=irrelevant,
    1=partially relevant, 2=fully relevant).

    DCG@K = sum_{i=1}^K (2^{rel_i} - 1) / log2(i + 1)
    """
    if not relevance_map:
        return 0.0

    cutoff = len(retrieved) if k is None else min(k, len(retrieved))
    if cutoff == 0:
        return 0.0

    seen_items: Set[Any] = set()
    dcg = 0.0
    for idx, item in enumerate(retrieved[:cutoff]):
        if item not in seen_items:
            seen_items.add(item)
            rel = float(relevance_map.get(item, 0.0))
            if rel > 0.0:
                dcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 2)

    # Calculate Ideal DCG (IDCG) sorting all available relevances descending
    ideal_rels = sorted(relevance_map.values(), reverse=True)[:cutoff]
    idcg = 0.0
    for idx, rel in enumerate(ideal_rels):
        if rel > 0.0:
            idcg += (math.pow(2.0, rel) - 1.0) / math.log2(idx + 2)

    if idcg == 0.0:
        return 0.0
    return round(min(1.0, dcg / idcg), 4)


def context_recall(
    ground_truth_claims: Sequence[str],
    retrieved_contexts: Sequence[str],
) -> Dict[str, Any]:
    """Calculate Context Recall: fraction of ground-truth statements supported by context."""
    if not ground_truth_claims:
        return {
            "total_claims": 0,
            "attributed_claims": 0,
            "context_recall": 1.0,
            "unattributed_claims": [],
        }

    combined_context = " ".join(retrieved_contexts or []).casefold()
    attributed = 0
    unattributed = []

    for claim in ground_truth_claims:
        clean_claim = claim.strip()
        if not clean_claim:
            continue
        claim_tokens = tokenize(clean_claim)
        # Content words excluding short stop words
        content_tokens = [t for t in claim_tokens if len(t) > 3]
        if not content_tokens:
            content_tokens = claim_tokens

        matched_tokens = sum(1 for t in content_tokens if t in combined_context)
        ratio = matched_tokens / len(content_tokens) if content_tokens else 0.0

        if ratio >= 0.70 or clean_claim.casefold() in combined_context:
            attributed += 1
        else:
            unattributed.append(clean_claim)

    total = len(ground_truth_claims)
    score = round(attributed / total, 4) if total > 0 else 1.0
    return {
        "total_claims": total,
        "attributed_claims": attributed,
        "context_recall": score,
        "unattributed_claims": unattributed,
    }


# -----------------------------------------------------------------------------
# Reranking Metrics
# -----------------------------------------------------------------------------

def evaluate_rank_movement(
    rank_before: Optional[int],
    rank_after: Optional[int],
) -> Dict[str, Any]:
    """Compare the rank of the first relevant document before vs after reranking.

    Ranks are 1-indexed integers, or None if the relevant item was not retrieved.
    """
    rr_before = round(1.0 / rank_before, 4) if rank_before and rank_before > 0 else 0.0
    rr_after = round(1.0 / rank_after, 4) if rank_after and rank_after > 0 else 0.0
    rr_gain = round(rr_after - rr_before, 4)

    if rank_before is None and rank_after is None:
        direction = "not_found"
        rank_delta = 0
    elif rank_before is None and rank_after is not None:
        direction = "promoted"
        rank_delta = 999
    elif rank_before is not None and rank_after is None:
        direction = "dropped"
        rank_delta = -999
    else:
        # rank_before - rank_after > 0 means rank improved (e.g. 4 -> 1 is +3)
        rank_delta = rank_before - rank_after
        if rank_delta > 0:
            direction = "improved"
        elif rank_delta < 0:
            direction = "degraded"
        else:
            direction = "unchanged"

    return {
        "rank_before": rank_before,
        "rank_after": rank_after,
        "rank_delta": rank_delta,
        "rr_before": rr_before,
        "rr_after": rr_after,
        "rr_gain": rr_gain,
        "direction": direction,
    }


def pairwise_inversions(
    ranking_a: Sequence[Any],
    ranking_b: Sequence[Any],
) -> Dict[str, Any]:
    """Count pairwise ranking order inversions between two rankings for common items."""
    b_index = {item: idx for idx, item in enumerate(ranking_b)}
    common = [item for item in ranking_a if item in b_index]
    n = len(common)

    if n <= 1:
        return {
            "total_pairs": 0,
            "concordant_pairs": 0,
            "inverted_pairs": 0,
            "inversion_ratio": 0.0,
        }

    concordant = 0
    inverted = 0

    for i in range(n):
        for j in range(i + 1, n):
            item_i = common[i]
            item_j = common[j]
            # In ranking_a, item_i comes before item_j (i < j)
            # In ranking_b, check if b_index[item_i] < b_index[item_j]
            if b_index[item_i] < b_index[item_j]:
                concordant += 1
            else:
                inverted += 1

    total_pairs = concordant + inverted
    ratio = round(inverted / total_pairs, 4) if total_pairs > 0 else 0.0
    return {
        "total_pairs": total_pairs,
        "concordant_pairs": concordant,
        "inverted_pairs": inverted,
        "inversion_ratio": ratio,
    }


def kendall_tau_distance(
    ranking_a: Sequence[Any],
    ranking_b: Sequence[Any],
) -> float:
    """Calculate normalized Kendall's Tau correlation coefficient [-1.0, 1.0].

    tau = (C - D) / (0.5 * n * (n - 1))
    """
    stats = pairwise_inversions(ranking_a, ranking_b)
    total = stats["total_pairs"]
    if total == 0:
        return 1.0
    c = stats["concordant_pairs"]
    d = stats["inverted_pairs"]
    return round((c - d) / total, 4)


def spearman_rank_correlation(
    ranking_a: Sequence[Any],
    ranking_b: Sequence[Any],
) -> float:
    """Calculate Spearman's Rank Correlation coefficient (rho) [-1.0, 1.0].

    rho = 1 - (6 * sum(d_i^2)) / (n * (n^2 - 1))
    """
    b_index = {item: idx + 1 for idx, item in enumerate(ranking_b)}
    common = [item for item in ranking_a if item in b_index]
    n = len(common)

    if n <= 1:
        return 1.0

    sum_d_sq = 0.0
    for idx_a, item in enumerate(common, start=1):
        idx_b = b_index[item]
        diff = idx_a - idx_b
        sum_d_sq += diff * diff

    rho = 1.0 - (6.0 * sum_d_sq) / (n * (n * n - 1.0))
    return round(rho, 4)


def rank_biased_overlap(
    ranking_a: Sequence[Any],
    ranking_b: Sequence[Any],
    p: float = 0.8,
) -> float:
    """Calculate Rank-Biased Overlap (RBO) with persistence parameter p in (0, 1).

    RBO accounts for top-weighted item similarity and indefinite list lengths.
    Uses the extrapolated definition (Webber et al., 2010) ensuring RBO(A, A) = 1.0.
    """
    if not ranking_a and not ranking_b:
        return 1.0
    if not ranking_a or not ranking_b:
        return 0.0

    k = max(len(ranking_a), len(ranking_b))
    if k == 0:
        return 1.0

    set_a: Set[Any] = set()
    set_b: Set[Any] = set()
    rbo_sum = 0.0

    for d in range(1, k + 1):
        if d <= len(ranking_a):
            set_a.add(ranking_a[d - 1])
        if d <= len(ranking_b):
            set_b.add(ranking_b[d - 1])

        overlap = len(set_a & set_b)
        agreement = overlap / d
        weight = math.pow(p, d - 1)
        rbo_sum += agreement * weight

    # Extrapolated RBO: (1 - p) * sum + p^k * agreement_at_k
    final_agreement = len(set_a & set_b) / k
    rbo = (1.0 - p) * rbo_sum + math.pow(p, k) * final_agreement
    return round(min(1.0, max(0.0, rbo)), 4)


# -----------------------------------------------------------------------------
# Evidence Grading Classification Metrics
# -----------------------------------------------------------------------------

def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = ("CORRECT", "AMBIGUOUS", "INCORRECT"),
) -> Dict[str, Any]:
    """Compute multi-class classification metrics: accuracy, macro-F1, per-class F1, and confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} true vs {len(y_pred)} pred")

    total = len(y_true)
    if total == 0:
        return {
            "total": 0,
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "per_class": {},
            "confusion_matrix": {l1: {l2: 0 for l2 in labels} for l1 in labels},
        }

    correct_predictions = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = round(correct_predictions / total, 4)

    # Initialize confusion matrix cm[true][pred]
    cm = {l1: {l2: 0 for l2 in labels} for l1 in labels}
    for yt, yp in zip(y_true, y_pred):
        true_lbl = yt if yt in cm else "OTHER"
        pred_lbl = yp if yp in cm.get(true_lbl, {}) else "OTHER"
        if true_lbl in cm and pred_lbl in cm[true_lbl]:
            cm[true_lbl][pred_lbl] += 1

    per_class = {}
    precisions, recalls, f1s = [], [], []

    for label in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp == label)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != label and yp == label)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp != label)
        support = sum(1 for yt in y_true if yt == label)

        prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
        rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
        f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) > 0 else 0.0

        per_class[label] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        if support > 0 or (tp + fp) > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    macro_precision = round(sum(precisions) / len(precisions), 4) if precisions else 0.0
    macro_recall = round(sum(recalls) / len(recalls), 4) if recalls else 0.0
    macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0

    return {
        "total": total,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def quote_validity(quote: Optional[str], context: Optional[str]) -> bool:
    """Verify that an evidence quote is non-empty and is a verbatim substring of context."""
    if not quote or not quote.strip() or not context:
        return False
    norm_quote = normalize_text(quote)
    norm_context = normalize_text(context)
    return norm_quote in norm_context


# -----------------------------------------------------------------------------
# Answer Quality & Token Overlap Metrics
# -----------------------------------------------------------------------------

def contains_all_terms(text: Optional[str], expected_terms: Sequence[str]) -> bool:
    """Check if all expected terms are present in the text (case-insensitive)."""
    norm = normalize_text(text)
    for term in expected_terms:
        if normalize_text(term) not in norm:
            return False
    return True


def token_overlap_f1(prediction: Optional[str], reference: Optional[str]) -> Dict[str, float]:
    """Compute token-level Precision, Recall, and F1 between prediction and reference."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        is_exact = pred_tokens == ref_tokens
        score = 1.0 if is_exact else 0.0
        return {"precision": score, "recall": score, "f1": score}

    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def rouge_n(
    prediction: Optional[str],
    reference: Optional[str],
    n: int = 1,
) -> Dict[str, float]:
    """Compute ROUGE-N precision, recall, and F1 based on n-gram co-occurrence."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if len(pred_tokens) < n or len(ref_tokens) < n:
        is_exact = pred_tokens == ref_tokens and bool(pred_tokens)
        score = 1.0 if is_exact else 0.0
        return {"precision": score, "recall": score, "f1": score}

    pred_ngrams = Counter(tuple(pred_tokens[i : i + n]) for i in range(len(pred_tokens) - n + 1))
    ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1))

    overlap = sum((pred_ngrams & ref_ngrams).values())
    total_pred = sum(pred_ngrams.values())
    total_ref = sum(ref_ngrams.values())

    precision = overlap / total_pred if total_pred > 0 else 0.0
    recall = overlap / total_ref if total_ref > 0 else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute Longest Common Subsequence (LCS) length between two token lists."""
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return 0
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if seq_a[i - 1] == seq_b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def rouge_l(
    prediction: Optional[str],
    reference: Optional[str],
) -> Dict[str, float]:
    """Compute ROUGE-L (Longest Common Subsequence) precision, recall, and F1."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        is_exact = pred_tokens == ref_tokens and bool(pred_tokens)
        score = 1.0 if is_exact else 0.0
        return {"precision": score, "recall": score, "f1": score}

    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def cosine_similarity(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
) -> float:
    """Compute cosine similarity between two numeric embedding vectors in [-1.0, 1.0]."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    sim = dot / (norm_a * norm_b)
    return round(float(sim), 4)


# -----------------------------------------------------------------------------
# Grounding & Attribution Metrics
# -----------------------------------------------------------------------------

def numerical_grounding_check(
    answer: str,
    evidence_facts: Sequence[str],
) -> Dict[str, Any]:
    """Verify that all numbers/dates in the answer are supported by retrieved evidence."""
    # Strip citation markers like [1], [2] so they are not treated as claimed numbers
    cleaned_answer = re.sub(r"\[\d+\]", " ", answer or "")
    answer_numbers = re.findall(r"\b\d+(?:\.\d+)?\b", cleaned_answer)

    evidence_text = " ".join(evidence_facts or [])
    cleaned_evidence = re.sub(r"\[\d+\]", " ", evidence_text)
    evidence_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", cleaned_evidence))

    unsupported = [num for num in answer_numbers if num not in evidence_numbers]
    is_grounded = len(unsupported) == 0

    return {
        "is_grounded": is_grounded,
        "answer_numbers": answer_numbers,
        "unsupported_numbers": unsupported,
        "grounding_ratio": round((len(answer_numbers) - len(unsupported)) / len(answer_numbers), 4)
        if answer_numbers else 1.0,
    }


def source_attribution_metrics(
    cited_sources: Sequence[str],
    expected_sources: Sequence[str],
) -> Dict[str, Any]:
    """Compute precision, recall, and F1 of cited sources against ground truth sources."""
    cited_set = set(cited_sources or [])
    exp_set = set(expected_sources or [])

    if not exp_set:
        precision = 1.0 if not cited_set else 0.0
        return {"precision": precision, "recall": 1.0, "f1": precision, "exact_match": cited_set == exp_set}

    if not cited_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_match": False}

    hits = len(cited_set & exp_set)
    precision = round(hits / len(cited_set), 4)
    recall = round(hits / len(exp_set), 4)
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_match": cited_set == exp_set,
        "has_overlap": hits > 0,
    }


def extract_atomic_claims(text: Optional[str]) -> List[str]:
    """Split generated answer into discrete, declarative atomic claim sentences."""
    if not text:
        return []
    cleaned = re.sub(
        r"^(?:sure|here is|based on the context|according to the policy|as per the provided documents)[,:\s]+",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    claims = []
    for s in raw_sentences:
        s = s.strip()
        s_clean = re.sub(r"\[\d+\]", "", s).strip()
        if not s_clean or re.match(r"^(?:in summary|in conclusion|thank you)\b", s_clean, re.I):
            continue
        # Keep terse numeric/value answers (e.g. "INR 800", "15 days") so
        # faithfulness is actively verified instead of vacuously returning 1.0.
        if len(s_clean) >= 8 or re.search(r"\d", s_clean):
            claims.append(s_clean)
    return claims


def claim_faithfulness_score(
    claims: Sequence[str],
    context: str,
) -> Dict[str, Any]:
    """Evaluate whether each atomic claim in an answer is supported by the context.

    RAG Triad Faithfulness:
        Faithfulness = Supported Claims / Total Claims
    """
    if not claims:
        return {
            "total_claims": 0,
            "supported_claims": 0,
            "faithfulness_score": 1.0,
            "unsupported_claims": [],
        }

    norm_context = normalize_text(context)
    supported = 0
    unsupported = []

    for claim in claims:
        norm_claim = normalize_text(claim)
        if norm_claim in norm_context:
            supported += 1
            continue

        claim_nums = re.findall(r"\b\d+(?:\.\d+)?\b", claim)
        context_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", context))
        nums_ok = all(n in context_nums for n in claim_nums)

        claim_tokens = [t for t in tokenize(claim) if len(t) > 3]
        if not claim_tokens:
            claim_tokens = tokenize(claim)

        matched = sum(1 for t in claim_tokens if t in norm_context)
        token_ratio = matched / len(claim_tokens) if claim_tokens else 0.0

        if nums_ok and token_ratio >= 0.70:
            supported += 1
        else:
            unsupported.append(claim)

    total = len(claims)
    score = round(supported / total, 4) if total > 0 else 1.0
    return {
        "total_claims": total,
        "supported_claims": supported,
        "faithfulness_score": score,
        "unsupported_claims": unsupported,
    }


def context_relevance_score(
    question: str,
    context_chunks: Sequence[str],
) -> Dict[str, Any]:
    """Compute Context Relevance / Signal-to-Noise Ratio of retrieved context.

    Relevance Score = Relevant Context Sentences / Total Context Sentences
    Noise Ratio = 1 - Relevance Score
    """
    all_sentences = []
    for chunk in context_chunks:
        for s in re.split(r"(?<=[.!?])\s+|\n+", chunk or ""):
            s = s.strip()
            if len(s) > 10:
                all_sentences.append(s)

    if not all_sentences:
        return {
            "total_sentences": 0,
            "relevant_sentences": 0,
            "relevance_score": 0.0,
            "noise_ratio": 1.0,
        }

    q_words = [t for t in tokenize(question) if len(t) > 2]
    q_stems = {w[:4] for w in q_words if len(w) >= 4} | set(q_words)

    relevant_sentences = 0
    for s in all_sentences:
        s_words = set(tokenize(s))
        s_stems = {w[:4] for w in s_words if len(w) >= 4} | s_words
        overlap = len(s_stems & q_stems)
        if overlap >= 2 or (q_stems and (overlap / len(q_stems)) >= 0.20):
            relevant_sentences += 1

    total = len(all_sentences)
    rel_score = round(relevant_sentences / total, 4)
    noise_ratio = round(1.0 - rel_score, 4)

    return {
        "total_sentences": total,
        "relevant_sentences": relevant_sentences,
        "relevance_score": rel_score,
        "noise_ratio": noise_ratio,
    }


# -----------------------------------------------------------------------------
# Abstention Metrics
# -----------------------------------------------------------------------------

def evaluate_abstention(cases: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute abstention metrics across evaluation cases."""
    total = len(cases)
    if total == 0:
        return {
            "total_cases": 0,
            "abstention_rate": 0.0,
            "true_abstentions": 0,
            "false_answers": 0,
            "true_answers": 0,
            "false_abstentions": 0,
            "accuracy": 0.0,
        }

    true_abstentions = 0
    false_answers = 0
    true_answers = 0
    false_abstentions = 0

    for case in cases:
        should_abstain = case.get("should_abstain", False)
        status = case.get("status", "")
        did_abstain = status == "abstained"

        if should_abstain and did_abstain:
            true_abstentions += 1
        elif should_abstain and not did_abstain:
            false_answers += 1
        elif not should_abstain and not did_abstain:
            true_answers += 1
        else:
            false_abstentions += 1

    abstention_accuracy = round(
        (true_abstentions + true_answers) / total, 4
    ) if total > 0 else 0.0

    abstention_target_cases = true_abstentions + false_answers
    abstention_rate = round(
        true_abstentions / abstention_target_cases, 4
    ) if abstention_target_cases > 0 else 1.0

    return {
        "total_cases": total,
        "true_abstentions": true_abstentions,
        "false_answers": false_answers,
        "true_answers": true_answers,
        "false_abstentions": false_abstentions,
        "abstention_rate": abstention_rate,
        "abstention_accuracy": abstention_accuracy,
    }


# -----------------------------------------------------------------------------
# Latency & Performance Statistics
# -----------------------------------------------------------------------------

def compute_latency_stats(latencies: Sequence[float]) -> Dict[str, Any]:
    """Compute statistical distribution of latencies: mean, min, max, std_dev, and percentiles."""
    if not latencies:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median_p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "std_dev": 0.0,
        }

    sorted_lats = sorted(latencies)
    n = len(sorted_lats)
    mean_val = sum(sorted_lats) / n
    variance = sum((x - mean_val) ** 2 for x in sorted_lats) / n
    std_dev = math.sqrt(variance)

    def percentile(p: float) -> float:
        k = (n - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return sorted_lats[int(k)]
        d0 = sorted_lats[int(f)] * (c - k)
        d1 = sorted_lats[int(c)] * (k - f)
        return d0 + d1

    return {
        "count": n,
        "mean": round(mean_val, 4),
        "min": round(sorted_lats[0], 4),
        "max": round(sorted_lats[-1], 4),
        "median_p50": round(percentile(0.50), 4),
        "p90": round(percentile(0.90), 4),
        "p95": round(percentile(0.95), 4),
        "p99": round(percentile(0.99), 4),
        "std_dev": round(std_dev, 4),
    }


# -----------------------------------------------------------------------------
# Reliability Statistics
# -----------------------------------------------------------------------------

def compute_reliability_stats(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute error rates and retry distributions across pipeline executions."""
    total = len(results)
    if total == 0:
        return {
            "total_cases": 0,
            "successful_cases": 0,
            "failed_cases": 0,
            "error_rate": 0.0,
            "retry_distribution": {},
        }

    failed = sum(1 for r in results if r.get("error") or r.get("status") == "error")
    successful = total - failed
    error_rate = round(failed / total, 4)

    retry_counts = Counter(r.get("attempts", 1) for r in results if not r.get("error"))

    return {
        "total_cases": total,
        "successful_cases": successful,
        "failed_cases": failed,
        "error_rate": error_rate,
        "retry_distribution": {f"attempts_{k}": v for k, v in sorted(retry_counts.items())},
    }


# -----------------------------------------------------------------------------
# Comparative Benchmarking Deltas
# -----------------------------------------------------------------------------

def compute_benchmark_deltas(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute performance deltas (candidate - baseline) across all evaluation dimensions."""
    deltas: Dict[str, Any] = {}

    def _diff(val_cand: Optional[float], val_base: Optional[float]) -> Dict[str, Any]:
        c = float(val_cand) if val_cand is not None else 0.0
        b = float(val_base) if val_base is not None else 0.0
        diff = round(c - b, 4)
        pct = round((diff / b) * 100.0, 2) if b != 0.0 else (0.0 if diff == 0.0 else 100.0)
        return {"baseline": b, "candidate": c, "delta": diff, "pct_change": pct}

    # Summary
    base_sum = baseline.get("summary", {})
    cand_sum = candidate.get("summary", {})
    deltas["summary"] = {
        "overall_pass_rate": _diff(cand_sum.get("overall_pass_rate"), base_sum.get("overall_pass_rate")),
        "runtime_seconds": _diff(cand_sum.get("total_runtime_seconds"), base_sum.get("total_runtime_seconds")),
    }

    # Retrieval (using hybrid or default method)
    base_ret = baseline.get("retrieval", {})
    cand_ret = candidate.get("retrieval", {})
    m_cand = "hybrid" if "hybrid" in cand_ret else next(iter(cand_ret), "")
    m_base = "dense" if "dense" in base_ret else next(iter(base_ret), "")

    if m_cand and m_base:
        s_c = cand_ret[m_cand]
        s_b = base_ret[m_base]
        deltas["retrieval"] = {
            "comparison": f"{m_cand.upper()} vs {m_base.upper()}",
            "recall@1": _diff(s_c.get("recall@1"), s_b.get("recall@1")),
            "recall@5": _diff(s_c.get("recall@5"), s_b.get("recall@5")),
            "precision@1": _diff(s_c.get("precision@1"), s_b.get("precision@1")),
            "precision@5": _diff(s_c.get("precision@5"), s_b.get("precision@5")),
            "mrr": _diff(s_c.get("mrr"), s_b.get("mrr")),
            "map@5": _diff(s_c.get("map@5"), s_b.get("map@5")),
            "graded_ndcg@5": _diff(s_c.get("graded_ndcg@5"), s_b.get("graded_ndcg@5")),
        }

    # Answer Generation
    base_ans = baseline.get("answer_generation", {})
    cand_ans = candidate.get("answer_generation", {})
    deltas["answer_generation"] = {
        "correctness_rate": _diff(cand_ans.get("correctness_rate"), base_ans.get("correctness_rate")),
        "grounding_rate": _diff(cand_ans.get("grounding_rate"), base_ans.get("grounding_rate")),
        "faithfulness_score": _diff(cand_ans.get("mean_faithfulness"), base_ans.get("mean_faithfulness")),
        "semantic_similarity": _diff(cand_ans.get("mean_semantic_similarity"), base_ans.get("mean_semantic_similarity")),
        "token_f1": _diff(cand_ans.get("mean_token_f1"), base_ans.get("mean_token_f1")),
        "rouge_l_f1": _diff(cand_ans.get("mean_rouge_l_f1"), base_ans.get("mean_rouge_l_f1")),
        "context_relevance": _diff(cand_ans.get("mean_context_relevance"), base_ans.get("mean_context_relevance")),
    }

    # Abstention
    base_abs = baseline.get("abstention", {})
    cand_abs = candidate.get("abstention", {})
    deltas["abstention"] = {
        "abstention_rate": _diff(cand_abs.get("abstention_rate"), base_abs.get("abstention_rate")),
        "false_answers": _diff(cand_abs.get("false_answers"), base_abs.get("false_answers")),
    }

    # Performance
    base_perf = baseline.get("performance", {})
    cand_perf = candidate.get("performance", {})
    deltas["performance"] = {
        "mean_latency": _diff(cand_perf.get("mean"), base_perf.get("mean")),
        "median_p50": _diff(cand_perf.get("median_p50"), base_perf.get("median_p50")),
        "p90": _diff(cand_perf.get("p90"), base_perf.get("p90")),
        "p95": _diff(cand_perf.get("p95"), base_perf.get("p95")),
    }

    return deltas
