"""Base runner interface for memory system evaluation."""

# ============================================================================
# BaseRunner abstract base class
# ============================================================================
# Why BaseRunner is needed:
#   The CAM experiments require fair comparison across three systems (Mem0 / A-Mem / CAM).
#   BaseRunner defines a unified four-method interface (ingest / answer / count / reset),
#   allowing EvalOrchestrator to transparently swap systems under test without
#   caring about their internal implementation.
#   This is the code embodiment of the "shared evaluation framework" described in paper §5 (experiment design).
# ============================================================================

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List


class BaseRunner(ABC):
    """Abstract interface for a memory system under evaluation.

    Each concrete runner wraps a complete memory system (extraction + storage
    + retrieval) and exposes a uniform interface for the EvalOrchestrator.
    """

    @abstractmethod
    def ingest_session(self, session_turns: List[Dict[str, Any]]) -> None:
        """Ingest one session of conversation into the memory system.

        Args:
            session_turns: List of {speaker, text, ...} dicts.
        """
        # Ingest one session of conversation turns into the memory system

    @abstractmethod
    def answer_question(self, question: str, top_k: int = 10, **kwargs) -> str:
        """Answer a question using stored memories.

        Args:
            question: The question to answer.
            top_k: Number of memories to retrieve.
            **kwargs: Additional context (category, adversarial_answer, etc.)
                      for systems with per-category prompts.

        Returns:
            The generated answer string.
        """
        # kwargs passes category/adversarial_answer so each runner can apply LoCoMo category-specific handling

    @abstractmethod
    def get_memory_count(self) -> int:
        """Return current number of stored memories."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all memories for a new conversation evaluation."""


# ============================================================================
# Shared LLM client factory
# ============================================================================
# Why shared: all runners use the same model (GPT-4o-mini) to ensure fair comparison.
# The temperature parameter is exposed to callers because different scenarios require different temperatures:
#   - Extraction / judging → temperature=0.0 (deterministic output)
#   - A-Mem cat5 answering → temperature=0.5 (slightly random)
# ============================================================================

def make_llm_client(api_key: str, model: str = "gpt-4o-mini") -> Callable[[str, str], str]:
    """Create a shared LLM client callable for all runners.

    Returns:
        Callable(system_prompt, user_prompt) -> response_text.
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key)

    def llm_client(system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        import time as _time
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if user_prompt:
            messages.append({"role": "user", "content": user_prompt})
        if not messages:
            return ""
        # Retry on transient API errors (400 JSON parse, timeout, connection)
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                if attempt < 2:
                    _time.sleep(2 ** attempt)
                    continue
                raise

    return llm_client


# ============================================================================
# Shared embedding function factory
# ============================================================================
# Why we pick all-MiniLM-L6-v2:
#   - 384-dim, lightweight and fast, suitable for local execution
#   - Mem0's evaluation code also uses HuggingFace embeddings (though with a different default model);
#     using the same model across runners keeps the vector space consistent
#   - Paper §5 explicitly fixes the embedding model as a control variable
# ============================================================================

def make_embed_fn(model_name: str = "all-MiniLM-L6-v2") -> Callable[[List[str]], Any]:
    """Create a shared embedding function for all runners.

    Returns:
        Callable(texts) -> numpy array of shape (N, D).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed_fn(texts: List[str]):
        return model.encode(texts, convert_to_numpy=True)

    return embed_fn
