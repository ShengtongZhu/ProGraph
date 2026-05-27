"""K-hop QA dataset generator for CAM experiments.

Generates controlled QA pairs that require exactly K memories from
K different semantic clusters to answer. Used for the "Accuracy vs K"
curve — CAM's most convincing figure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from prograph.data.clustering import cluster_memories, cluster_summary, embed_memories
from prograph.data.locomo_loader import load_locomo_observations


# ─── Prompts ───

# ─── v1 prompt: speculative questions (kept but no longer used by default) ───
GENERATION_PROMPT_V1 = """I will give you {k} memories about two people from their conversations.
Generate a natural question that requires ALL {k} memories to answer correctly.
The question should connect information across these different aspects of their lives.

If you cannot create a natural question that truly requires ALL {k} memories, respond with exactly "SKIP".

Memories:
{memories}

Respond in this JSON format only:
{{"question": "your question here", "answer": "the correct answer here"}}
Or respond with: SKIP"""

# ─── v2 prompt: factual multi-hop questions (default) ───
# Key change: require generating factual questions with a unique short answer,
# rather than speculative questions like "how might X relate to Y".
# The answer must be a concrete name/date/place/number, and missing any single memory makes it unanswerable.
GENERATION_PROMPT = """I will give you {k} factual memories about two people.
Generate a FACTUAL question that can ONLY be answered by combining specific details from ALL {k} memories.

RULES:
1. The answer must be a SHORT, SPECIFIC fact (a name, date, number, place, or concrete detail) — NOT a speculation or opinion.
2. The question must require information from EVERY memory to answer. If you can answer it with fewer memories, it's not a good question.
3. The question should chain facts: e.g., "What instrument does the friend of the person who attended the LGBTQ support group play?" requires knowing (1) who attended the group, (2) who their friend is, (3) what instrument that friend plays.
4. Do NOT generate questions like "How might X relate to Y?" or "What could X mean for Y?" — these are speculative, not factual.

If you cannot create a factual multi-hop question that truly requires ALL {k} memories, respond with exactly "SKIP".

Memories:
{memories}

Respond in this JSON format only:
{{"question": "your factual question here", "answer": "short specific answer (a few words)"}}
Or respond with: SKIP"""

NECESSITY_CHECK_PROMPT = """Can you give the EXACT, SPECIFIC answer to this question using ONLY the memories below?
If yes, provide the precise answer. If the memories are insufficient to give a specific factual answer, respond with exactly "UNANSWERABLE".

Do NOT guess or speculate. Only answer if the memories contain the specific information needed.

Memories:
{memories}

Question: {question}"""


def generate_khop_dataset(
    json_path: str | Path,
    conv_id: int,
    llm_client: Callable[[str, str], str],
    embed_fn: Callable[[List[str]], np.ndarray],
    k_range: Tuple[int, int] = (1, 8),
    samples_per_k: int = 50,
    max_attempts_per_sample: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate K-hop QA dataset for one LoCoMo conversation.

    Args:
        json_path: Path to locomo10.json.
        conv_id: Conversation index (0-9).
        llm_client: Callable(system_prompt, user_prompt) -> response_text.
        embed_fn: Callable(texts) -> (N, D) embeddings.
        k_range: (min_k, max_k) inclusive.
        samples_per_k: Target number of validated QAs per K value.
        max_attempts_per_sample: Max retries per desired sample.
        seed: Random seed for reproducibility.

    Returns:
        Dict with keys: conv_id, qas, cluster_info, skip_rates.
    """
    memories = load_locomo_observations(json_path, conv_id)
    embeddings = embed_fn([m["text"] for m in memories])
    labels, best_k, scores = cluster_memories(embeddings)
    summaries = cluster_summary(memories, labels, embeddings)

    all_qas: List[Dict[str, Any]] = []
    skip_rates: Dict[int, float] = {}

    for k in range(k_range[0], k_range[1] + 1):
        max_attempts = samples_per_k * max_attempts_per_sample
        qas, skip_count = generate_controlled_khop(
            memories, labels, llm_client, k,
            target_count=samples_per_k,
            max_attempts=max_attempts,
            seed=seed + k,
        )
        all_qas.extend(qas)
        total_attempts = len(qas) + skip_count
        skip_rates[k] = skip_count / total_attempts if total_attempts > 0 else 0.0

    return {
        "conv_id": conv_id,
        "qas": all_qas,
        "cluster_info": {
            "n_clusters": best_k,
            "silhouette_scores": scores,
            "summaries": summaries,
        },
        "skip_rates": skip_rates,
    }


def generate_controlled_khop(
    memories: List[Dict[str, Any]],
    labels: np.ndarray,
    llm_client: Callable[[str, str], str],
    k: int,
    target_count: int = 50,
    max_attempts: int = 250,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], int]:
    """Generate controlled K-hop questions for a specific K.

    Samples K memories from K different clusters, asks LLM to generate
    a question requiring all K. Validates necessity.

    Returns:
        (valid_qas, total_skip_count)
    """
    rng = np.random.RandomState(seed)
    valid_qas: List[Dict[str, Any]] = []
    skip_count = 0
    qa_index = 0

    for _ in range(max_attempts):
        if len(valid_qas) >= target_count:
            break

        sampled = _sample_cross_cluster(memories, labels, k, rng)
        if sampled is None:
            skip_count += 1
            continue

        # Format memories for prompt
        mem_texts = "\n".join(
            f"[{i}] {m['text']}" for i, m in enumerate(sampled)
        )

        response = llm_client(
            "You are a question generator for memory evaluation.",
            GENERATION_PROMPT.format(k=k, memories=mem_texts),
        )

        parsed = _parse_generation_response(response)
        if parsed is None:
            skip_count += 1
            continue

        # Build evidence mapping
        mem_id_to_text = {m["mem_id"]: m["text"] for m in sampled}

        # Validate necessity
        if not validate_necessity(
            parsed, mem_id_to_text, llm_client
        ):
            skip_count += 1
            continue

        # Build QA record
        conv_id = sampled[0].get("conv_id", 0)
        qa = {
            "qa_id": f"khop_conv{conv_id}_k{k}_{qa_index:03d}",
            "question": parsed["question"],
            "answer": parsed["answer"],
            "evidence_mem_ids": [m["mem_id"] for m in sampled],
            "evidence_texts": [m["text"] for m in sampled],
            "k": k,
            "clusters": [int(labels[memories.index(m)]) for m in sampled],
            "validated": True,
        }
        valid_qas.append(qa)
        qa_index += 1

    return valid_qas, skip_count


def validate_necessity(
    qa: Dict[str, str],
    evidence_memories: Dict[str, str],
    llm_client: Callable[[str, str], str],
) -> bool:
    """Check if removing any 1 evidence memory makes the question unanswerable.

    For each evidence memory, remove it and ask LLM if it can still answer.
    If LLM can answer without any memory → that memory is not necessary → fail.

    Returns True only if ALL evidence memories are necessary.
    """
    question = qa["question"]

    for remove_id in evidence_memories:
        remaining = {
            mid: text for mid, text in evidence_memories.items()
            if mid != remove_id
        }
        if not remaining:
            continue

        mem_texts = "\n".join(
            f"- {text}" for text in remaining.values()
        )

        response = llm_client(
            "You are an answer evaluator.",
            NECESSITY_CHECK_PROMPT.format(
                memories=mem_texts, question=question
            ),
        )

        if "unanswerable" not in response.lower():
            return False

    return True


def _sample_cross_cluster(
    memories: List[Dict[str, Any]],
    labels: np.ndarray,
    k: int,
    rng: np.random.RandomState,
) -> Optional[List[Dict[str, Any]]]:
    """Sample K memories from K different clusters.

    Returns None if there aren't enough clusters.
    """
    unique_clusters = list(set(labels))
    if len(unique_clusters) < k:
        return None

    chosen_clusters = rng.choice(unique_clusters, size=k, replace=False)
    sampled = []
    for cluster_id in chosen_clusters:
        cluster_indices = [i for i, l in enumerate(labels) if l == cluster_id]
        idx = rng.choice(cluster_indices)
        sampled.append(memories[idx])

    return sampled


def _parse_generation_response(response: str) -> Optional[Dict[str, str]]:
    """Parse LLM response: JSON with question/answer, or SKIP.

    Returns None for SKIP or unparseable responses.
    """
    stripped = response.strip()
    if stripped.upper() == "SKIP" or stripped.upper().startswith("SKIP"):
        return None

    try:
        start = stripped.find("{")
        end = stripped.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(stripped[start:end])
            if "question" in data and "answer" in data:
                q = str(data["question"]).strip()
                a = str(data["answer"]).strip()
                if q and a:
                    return {"question": q, "answer": a}
    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    return None


def save_khop_dataset(
    dataset: Dict[str, Any],
    output_path: str | Path,
) -> None:
    """Save K-hop dataset to JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2, default=str)
