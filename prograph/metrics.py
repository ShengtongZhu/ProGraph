"""Traditional NLP evaluation metrics for LoCoMo QA.

Implements F1, BLEU-1, ROUGE-L, ROUGE-2, METEOR (simplified), and SBERT Similarity
without external NLP dependencies (nltk, rouge-score, etc.).

These complement LLM-as-Judge by providing deterministic, reproducible scores
that are directly comparable with A-Mem and LoCoMo leaderboard results.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Dict, List, Optional

import numpy as np


def tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer, lowercased."""
    text = str(text)  # Handle non-string inputs (e.g., int gold answers)
    for ch in ".,;:!?()[]{}\"'-/":
        text = text.replace(ch, " ")
    return [t for t in text.lower().split() if t]


# ─── Token F1 ───


def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 between prediction and reference.

    F1 = 2 * precision * recall / (precision + recall)
    where precision = |pred ∩ ref| / |pred|, recall = |pred ∩ ref| / |ref|
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)

    # Intersection: min count for each shared token
    overlap = sum((pred_counts & ref_counts).values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


# ─── BLEU-1 ───


def bleu1(prediction: str, reference: str) -> float:
    """BLEU-1: unigram precision with brevity penalty.

    BP = exp(1 - ref_len/pred_len) if pred_len < ref_len, else 1.0
    BLEU-1 = BP * unigram_precision
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens:
        return 0.0
    if not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)

    # Clipped unigram precision
    clipped = sum(min(pred_counts[t], ref_counts[t]) for t in pred_counts)
    precision = clipped / len(pred_tokens)

    # Brevity penalty
    bp = math.exp(1 - len(ref_tokens) / len(pred_tokens)) if len(pred_tokens) < len(ref_tokens) else 1.0

    return bp * precision


# ─── ROUGE-2 ───


def _ngrams(tokens: List[str], n: int) -> Counter:
    """Extract n-gram counter from token list."""
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def rouge2(prediction: str, reference: str) -> float:
    """ROUGE-2: bigram recall (F-measure).

    ROUGE-2 = 2 * P * R / (P + R) where P and R are bigram precision and recall.
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if len(pred_tokens) < 2 or len(ref_tokens) < 2:
        return 0.0

    pred_bigrams = _ngrams(pred_tokens, 2)
    ref_bigrams = _ngrams(ref_tokens, 2)

    overlap = sum((pred_bigrams & ref_bigrams).values())
    if overlap == 0:
        return 0.0

    precision = overlap / sum(pred_bigrams.values())
    recall = overlap / sum(ref_bigrams.values())
    return 2 * precision * recall / (precision + recall)


# ─── ROUGE-L ───


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L: F-measure based on Longest Common Subsequence.

    Uses LCS length to compute precision and recall, then F1.
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    lcs_len = _lcs_length(pred_tokens, ref_tokens)
    if lcs_len == 0:
        return 0.0

    precision = lcs_len / len(pred_tokens)
    recall = lcs_len / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _lcs_length(a: List[str], b: List[str]) -> int:
    """Longest Common Subsequence length via DP. O(m*n) time and O(min(m,n)) space."""
    if len(a) < len(b):
        a, b = b, a  # ensure b is shorter for space optimization
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


# ─── METEOR (simplified) ───


def meteor(prediction: str, reference: str) -> float:
    """Simplified METEOR: unigram F-mean with recall bias + chunk penalty.

    Full METEOR uses WordNet synonyms and stemming. This simplified version
    uses exact unigram matching with METEOR's harmonic mean weighting
    (α=0.9 recall bias) and chunk penalty (γ=0.5, β=3).
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return 1.0 if pred_tokens == ref_tokens else 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)

    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)

    # Weighted harmonic mean (α=0.9 favors recall)
    # F_mean = P*R / (α*P + (1-α)*R) — standard METEOR formula (Banerjee & Lavie, 2005)
    alpha = 0.9
    f_mean = 1.0 / (alpha / recall + (1 - alpha) / precision) if precision > 0 and recall > 0 else 0.0

    # Chunk penalty: penalizes fragmented matches
    chunks = _count_chunks(pred_tokens, ref_tokens)
    if overlap > 0:
        frag = chunks / overlap
    else:
        frag = 0.0
    gamma, beta = 0.5, 3.0
    penalty = gamma * (frag ** beta)

    return f_mean * (1 - penalty)


def _count_chunks(pred: List[str], ref: List[str]) -> int:
    """Count contiguous chunks of matched tokens.

    A chunk is a maximal sequence of adjacent tokens in pred that also
    appear adjacently in ref (in order).
    """
    # Build mapping: ref_token → list of positions
    ref_positions: Dict[str, List[int]] = {}
    for i, t in enumerate(ref):
        ref_positions.setdefault(t, []).append(i)

    # Find aligned positions for each pred token (greedy left-to-right)
    aligned: List[int] = []
    used_ref: set = set()
    for t in pred:
        if t in ref_positions:
            for pos in ref_positions[t]:
                if pos not in used_ref:
                    aligned.append(pos)
                    used_ref.add(pos)
                    break

    if not aligned:
        return 0

    # Count chunks: a new chunk starts when alignment is not consecutive
    chunks = 1
    for i in range(1, len(aligned)):
        if aligned[i] != aligned[i - 1] + 1:
            chunks += 1
    return chunks


# ─── SBERT Similarity ───


def sbert_similarity(
    prediction: str,
    reference: str,
    embed_fn: Callable[[List[str]], np.ndarray],
) -> float:
    """Sentence-level cosine similarity using the provided embedding function."""
    if not prediction.strip() or not reference.strip():
        return 0.0

    embeds = embed_fn([prediction, reference])
    a = embeds[0]
    b = embeds[1]
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ─── Batch computation ───


def compute_all_metrics(
    prediction: str,
    reference: str,
    embed_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
) -> Dict[str, float]:
    """Compute all traditional metrics for one QA pair.

    Args:
        prediction: Model's predicted answer.
        reference: Gold answer.
        embed_fn: Optional embedding function for SBERT similarity.

    Returns:
        Dict with keys: f1, bleu1, rouge_l, rouge_2, meteor, sbert_sim.
        sbert_sim is None if embed_fn is not provided.
    """
    result = {
        "f1": token_f1(prediction, reference),
        "bleu1": bleu1(prediction, reference),
        "rouge_l": rouge_l(prediction, reference),
        "rouge_2": rouge2(prediction, reference),
        "meteor": meteor(prediction, reference),
    }
    if embed_fn is not None:
        result["sbert_sim"] = sbert_similarity(prediction, reference, embed_fn)
    return result
