"""Data models for CAM citation tracking and graph structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class CitationLog:
    """A single query-response citation record.

    Captures which memories were retrieved, which were actually cited by
    the LLM, and the context (query, session, timestamp).
    """

    log_id: str
    query_id: str
    query_text: str
    timestamp: datetime
    session_id: str
    memory_ids_retrieved: List[str]
    retrieval_scores: Dict[str, float]
    memory_ids_cited: List[str]
    response_text: str

    @property
    def citation_pairs(self) -> List[Tuple[str, str]]:
        """All C(K,2) co-citation pairs from cited memories.

        If 3 memories are cited [A, B, C], returns [(A,B), (A,C), (B,C)].
        Each pair is sorted to ensure canonical ordering.
        """
        cited = self.memory_ids_cited
        return [
            (min(cited[i], cited[j]), max(cited[i], cited[j]))
            for i in range(len(cited))
            for j in range(i + 1, len(cited))
        ]


@dataclass
class EdgeData:
    """Edge in the memory association graph.

    Represents a co-occurrence relationship between two memories.
    co_cite_count tracks co-occurrence frequency (citations or retrievals).
    """

    mem_a: str
    mem_b: str
    co_cite_count: int
    first_seen: datetime
    last_seen: Optional[datetime] = None
    sessions: Set[str] = field(default_factory=set)


@dataclass
class GraphCandidate:
    """A candidate memory discovered via graph expansion."""

    mem_id: str
    max_strength: float
    source_seeds: List[str] = field(default_factory=list)
    propagated_score: float = 0.0


@dataclass
class RetrievalResult:
    """A single memory in the final retrieval results."""

    mem_id: str
    score: float
    source: str  # "base" or "graph"
    linked_from: List[str] = field(default_factory=list)


