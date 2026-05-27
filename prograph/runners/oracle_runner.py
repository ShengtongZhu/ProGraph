"""Oracle Retrieval Runner — gold evidence as context.

Upper-bound reference: instead of retrieving via any mechanism, we give the LLM
exactly the gold evidence observations that were annotated for each question.
This isolates the LLM's reasoning capability from any retrieval quality, and
represents the accuracy achievable by a hypothetical memory system with
perfect retrieval.

Unlike FullContext (which provides the entire conversation), Oracle provides
only the specific gold-annotated observations---typically 1-5 sentences per
question at K=1-5.

This runner is only valid on benchmarks that provide per-question evidence
annotations (e.g., MemHop).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from prograph.runners.base import BaseRunner


_ANSWER_SYSTEM = """Answer the question based on the provided evidence statements.
Give a short, specific answer (a name, date, number, or fact).
If the evidence does not contain the answer, say "I don't know"."""

_ANSWER_USER = """Evidence:
{context}

Question: {question}

Answer:"""


class OracleRunner(BaseRunner):
    """Retrieves gold evidence per question from the benchmark annotations."""

    def __init__(self, llm_client: Callable[[str, str], str]):
        self.llm_client = llm_client
        # Oracle does not need to ingest: evidence is carried by the question

    def ingest_session(self, session_turns: List[Dict[str, Any]]) -> None:
        # No-op: all evidence is looked up per-question
        pass

    def answer_question(
        self,
        question: str,
        top_k: int = 10,
        evidence: List[Dict[str, Any]] = None,
        **kwargs,
    ) -> str:
        """Answer using gold evidence texts passed via the `evidence` kwarg.

        `evidence` is a list of dicts with at least a 'text' field, as
        provided in MemHop question annotations.
        """
        if not evidence:
            return self.llm_client("", f"Question: {question}\nAnswer: I don't know")

        evidence_texts = []
        for e in evidence:
            text = e.get("text") if isinstance(e, dict) else str(e)
            if text:
                evidence_texts.append(f"- {text}")

        context = "\n".join(evidence_texts) if evidence_texts else "(no evidence)"
        return self.llm_client(
            _ANSWER_SYSTEM,
            _ANSWER_USER.format(context=context, question=question),
        )

    def get_memory_count(self) -> int:
        return 0

    def reset(self) -> None:
        pass
