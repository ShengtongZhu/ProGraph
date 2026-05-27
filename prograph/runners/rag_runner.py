"""RAG baseline runner — no memory extraction, directly retrieves from raw conversation chunks.

This baseline skips the extraction step entirely. It stores raw conversation
turns as chunks and retrieves via embedding similarity. This isolates the
value of memory extraction: if extraction-based systems beat RAG, the
extraction step adds value beyond simple chunk retrieval.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np

from prograph.runners.base import BaseRunner


# Unified answer prompt (matches other runners for fair comparison)
RAG_ANSWER_SYSTEM = "Answer the question based on the provided conversation excerpts. Give a short, specific answer."

RAG_ANSWER_USER = """Conversation excerpts:
{context}

Question: {question}

Answer:"""


class RAGRunner(BaseRunner):
    """RAG baseline: chunk raw conversations, retrieve via cosine similarity.

    No extraction, no memory graph. Just raw text → embedding → retrieve → answer.
    """

    def __init__(
        self,
        llm_client: Callable[[str, str], str],
        embed_fn: Callable[[List[str]], np.ndarray],
        chunk_size: int = 4,  # Number of turns per chunk
        top_k: int = 10,
    ) -> None:
        self.llm_client = llm_client
        self.embed_fn = embed_fn
        self.chunk_size = chunk_size
        self.top_k = top_k

        self._reset_state()

    def _reset_state(self) -> None:
        self.chunks: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def ingest_session(self, session_turns: List[Dict[str, Any]]) -> None:
        """Chunk raw conversation turns and compute embeddings."""
        # Group by chunk_size
        new_chunks = []
        for i in range(0, len(session_turns), self.chunk_size):
            batch = session_turns[i:i + self.chunk_size]
            chunk_text = "\n".join(
                f"{t.get('speaker', 'Unknown')}: {t['text']}" for t in batch
            )
            new_chunks.append(chunk_text)

        if not new_chunks:
            return

        # Compute embeddings
        new_embeds = self.embed_fn(new_chunks)
        self.chunks.extend(new_chunks)
        if self.embeddings is None or len(self.embeddings) == 0:
            self.embeddings = new_embeds
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeds])

    def answer_question(self, question: str, top_k: int = 10, **kwargs) -> str:
        """Retrieve top-k chunks via cosine similarity and answer."""
        if not self.chunks:
            return self.llm_client(RAG_ANSWER_SYSTEM, f"Question: {question}")

        k = min(top_k or self.top_k, len(self.chunks))

        # Cosine retrieval
        q_embed = self.embed_fn([question])
        mem_norm = self.embeddings / (
            np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9
        )
        q_norm = q_embed / (np.linalg.norm(q_embed, axis=1, keepdims=True) + 1e-9)
        scores = (q_norm @ mem_norm.T).flatten()
        top_indices = np.argsort(-scores)[:k]

        context = "\n---\n".join(self.chunks[i] for i in top_indices)
        user_prompt = RAG_ANSWER_USER.format(context=context, question=question)
        return self.llm_client(RAG_ANSWER_SYSTEM, user_prompt)

    def get_memory_count(self) -> int:
        return len(self.chunks)

    def reset(self) -> None:
        self._reset_state()
