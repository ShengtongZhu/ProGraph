"""Full-context baseline runner — puts ALL conversation history in the prompt.

This serves as the performance UPPER BOUND. It skips extraction and retrieval
entirely, giving the LLM access to every conversation turn. Performance
above this baseline is impossible; the gap between other systems and this
baseline measures information loss from extraction + retrieval.

Note: for long conversations this may exceed context window limits.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from prograph.runners.base import BaseRunner


FULLCONTEXT_ANSWER_SYSTEM = "Answer the question based on the full conversation history below. Give a short, specific answer."

FULLCONTEXT_ANSWER_USER = """Full conversation history:
{context}

Question: {question}

Answer:"""


class FullContextRunner(BaseRunner):
    """Full-context baseline: store all turns, put everything in prompt.

    No extraction, no retrieval. The LLM sees the entire conversation.
    Serves as the upper bound for system comparison.
    """

    def __init__(
        self,
        llm_client: Callable[[str, str], str],
        max_turns: int = 2000,  # Prevent exceeding context window
    ) -> None:
        self.llm_client = llm_client
        self.max_turns = max_turns
        self._reset_state()

    def _reset_state(self) -> None:
        self.all_turns: List[str] = []

    def ingest_session(self, session_turns: List[Dict[str, Any]]) -> None:
        """Store all turns as formatted strings."""
        for t in session_turns:
            speaker = t.get("speaker", "Unknown")
            text = t["text"]
            self.all_turns.append(f"{speaker}: {text}")

    def answer_question(self, question: str, top_k: int = 10, **kwargs) -> str:
        """Answer using full conversation history as context."""
        # If there are too many turns, take the most recent max_turns
        turns_to_use = self.all_turns[-self.max_turns:]
        context = "\n".join(turns_to_use)

        user_prompt = FULLCONTEXT_ANSWER_USER.format(
            context=context, question=question,
        )
        return self.llm_client(FULLCONTEXT_ANSWER_SYSTEM, user_prompt)

    def get_memory_count(self) -> int:
        return len(self.all_turns)

    def reset(self) -> None:
        self._reset_state()
