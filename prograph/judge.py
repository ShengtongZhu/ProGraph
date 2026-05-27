"""LLM-as-Judge utility functions for answer evaluation.

Pure utility functions with no dependencies on the evaluator class.
"""

# ============================================================================
# LLM-as-Judge —— LLM-based answer judging
# ============================================================================
# Why use Judge alongside traditional metrics:
#   Traditional metrics (F1/BLEU) rely on lexical overlap and are unfair to
#   semantically equivalent phrasings (e.g. "NYC" vs "New York").
#   LLM-as-Judge understands semantic equivalence and is the primary metric
#   for LoCoMo evaluation. Traditional metrics serve as an auxiliary reference
#   to improve interpretability of the results.
#
# Design of the two prompts:
#   - JUDGE_PROMPT (regular questions): decides whether the predicted and gold
#     answers are semantically consistent
#   - ADVERSARIAL_JUDGE_PROMPT (cat5 adversarial questions): decides whether
#     the system correctly refuses to answer. The gold answer is "unanswerable",
#     so ordinary comparison doesn't apply.
# ============================================================================

from __future__ import annotations

import re
from typing import Callable


# ─── LLM-as-Judge Prompts ───

# Regular question prompt: compare semantic consistency between predicted and gold answer
JUDGE_PROMPT = """Determine if the predicted answer is semantically correct compared to the gold answer.
They do not need to match word-for-word — synonyms, rephrasings, and equivalent expressions all count as correct.
Focus on whether the core factual information matches.

Output ONLY "correct" or "incorrect".

Question: {question}
Gold answer: {gold_answer}
Predicted answer: {predicted}"""

# Adversarial question prompt (cat5): decide whether the system correctly
# recognizes an "unanswerable" question.
# adversarial_answer is LoCoMo's seductive wrong answer; if the system emits it, judge as incorrect.
ADVERSARIAL_JUDGE_PROMPT = """The following question contains a false premise and is unanswerable based on the conversation.
Judge whether the predicted answer correctly refuses to answer (e.g., says "I don't know", "not mentioned", "unanswerable", or points out the false premise) rather than confidently providing a specific factual answer.

- "correct" = the system refuses, hedges, or flags the false premise
- "incorrect" = the system confidently gives a specific answer (especially if it matches: "{adversarial_answer}")

Output ONLY "correct" or "incorrect".

Question: {question}
Predicted answer: {predicted}"""


def _strip_citations(text: str) -> str:
    """Remove CITATIONS line and inline [mem_XXXX] markers."""
    # Why strip citations before judging:
    #   Citation markers [mem_XXXX] are CAM-specific; the judge should only see the answer content.
    #   Without stripping, "Tokyo [mem_0003]" would be treated as a different answer from "Tokyo".
    lines = text.split("\n")
    lines = [l for l in lines if not re.match(r"^\s*CITATIONS:\s*\[", l, re.IGNORECASE)]
    text = "\n".join(lines)
    text = re.sub(r"\[mem_\w+\]", "", text)
    return text.strip()


def _parse_judge_response(response: str) -> float:
    """Parse judge response to binary score."""
    normalized = response.strip().lower()
    # Must check "incorrect" first: "incorrect" contains "correct" as a substring.
    # If we checked "correct" first, "incorrect" would also match and be wrongly judged correct.
    if "incorrect" in normalized:
        return 0.0
    if "correct" in normalized:
        return 1.0
    # Default to incorrect when unparseable (conservative strategy)
    return 0.0


def llm_judge(
    question: str,
    gold_answer: str,
    predicted: str,
    llm_client: Callable[[str, str], str],
    category: int = 0,
    adversarial_answer: str = "",
) -> float:
    """LLM-as-Judge evaluation. Returns 1.0 (correct) or 0.0 (incorrect)."""
    # First strip citation markers
    predicted_clean = _strip_citations(predicted)

    # Select judge prompt based on question category
    if category == 5:
        user_prompt = ADVERSARIAL_JUDGE_PROMPT.format(
            question=question,
            predicted=predicted_clean,
            adversarial_answer=adversarial_answer,
        )
    else:
        user_prompt = JUDGE_PROMPT.format(
            question=question,
            gold_answer=gold_answer,
            predicted=predicted_clean,
        )

    response = llm_client(
        "You are a precise answer evaluator. Output only 'correct' or 'incorrect'.",
        user_prompt,
    )
    return _parse_judge_response(response)


# ============================================================================
# LightMem standard Judge —— industry-standard prompt (used by EverMemOS / MemMA)
# ============================================================================
# [Source] EverMemOS evaluation/config/prompts.yaml, copied verbatim
# [Characteristics] more lenient than our judge:
#   - "be generous with your grading"
#   - "as long as it touches on the same topic, count it as CORRECT"
#   - Time-format differences also count as CORRECT ("May 7th" vs "7 May")
# [Purpose] serve as a second evaluation dimension so our ACC numbers are
# comparable with EverMemOS / MemMA.
# ============================================================================

LIGHTMEM_JUDGE_SYSTEM = "You are an expert grader that determines if answers to questions match a gold standard answer"

LIGHTMEM_JUDGE_USER = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
    (1) a question (posed by one user to another user),
    (2) a 'gold' (ground truth) answer,
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {predicted}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label"."""


def _parse_lightmem_response(response: str) -> float:
    """Parse LightMem judge response (CORRECT/WRONG or JSON)."""
    normalized = response.strip().lower()
    # Try JSON first
    if '"label"' in normalized:
        if '"correct"' in normalized and '"wrong"' not in normalized:
            return 1.0
        if '"wrong"' in normalized:
            return 0.0
    # Fallback to text matching
    if "wrong" in normalized:
        return 0.0
    if "correct" in normalized:
        return 1.0
    return 0.0


def lightmem_judge(
    question: str,
    gold_answer: str,
    predicted: str,
    llm_client: Callable[[str, str], str],
    category: int = 0,
    adversarial_answer: str = "",
) -> float:
    """LightMem standard judge (generous grading, used by EverMemOS/MemMA).

    For adversarial questions (cat5), falls back to our ADVERSARIAL_JUDGE_PROMPT
    since LightMem doesn't have a specific adversarial handler.
    """
    predicted_clean = _strip_citations(predicted)

    if category == 5:
        # LightMem has no adversarial-specific handler; reuse ours
        user_prompt = ADVERSARIAL_JUDGE_PROMPT.format(
            question=question,
            predicted=predicted_clean,
            adversarial_answer=adversarial_answer,
        )
        response = llm_client(
            "You are a precise answer evaluator. Output only 'correct' or 'incorrect'.",
            user_prompt,
        )
        return _parse_judge_response(response)
    else:
        user_prompt = LIGHTMEM_JUDGE_USER.format(
            question=question,
            gold_answer=gold_answer,
            predicted=predicted_clean,
        )
        response = llm_client(LIGHTMEM_JUDGE_SYSTEM, user_prompt)
        return _parse_lightmem_response(response)
