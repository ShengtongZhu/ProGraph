"""Citation Tracker: parse LLM responses to extract citation information."""

# ============================================================================
# CitationTracker —— citation parser (paper §3.3)
# ============================================================================
# CAM requires the LLM to mark citations in its answers (e.g. [mem_0003]).
# This module extracts cited memory IDs from the response and produces a
# CitationLog used to update the co-citation graph.
#
# Two parsing strategies:
#   1. Primary: match the trailing summary line "CITATIONS: [mem_001, mem_003, ...]"
#      Pro: format is explicit, less likely to miss or mismatch
#   2. Fallback: regex scan for [mem_XXX] inline markers in the full text
#      Use: if the LLM did not produce a summary line (poor instruction following),
#      we can still recover citations
#
# Hallucination filtering:
#   The LLM may "invent" memory IDs that don't exist (e.g. cite [mem_9999]
#   when only mem_0001-0010 were retrieved). All parsed IDs are intersected
#   with the actually retrieved ID set for validation.
#
# Lowercase normalization:
#   The LLM may output "Mem_001" or "MEM_001"; everything is lowercased before matching.
# ============================================================================

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Dict, List, Optional

from prograph.models import CitationLog


class CitationTracker:
    """Parses LLM responses to extract which memories were cited.

    Two parsing strategies:
    1. Primary: look for CITATIONS: [mem_001, mem_003, ...] summary line
    2. Fallback: regex scan for [mem_XXX] inline patterns

    All cited IDs are validated against the retrieved set to prevent
    hallucinated citations.
    """

    # Primary strategy regex: matches "CITATIONS: [mem_001, mem_003, mem_012]"
    CITATION_SUMMARY_RE = re.compile(
        r"CITATIONS:\s*\[([^\]]*)\]", re.IGNORECASE
    )
    # Fallback strategy regex: matches inline [mem_001] or [mem_abc123]
    INLINE_CITATION_RE = re.compile(r"\[(mem_\w+)\]")

    def parse_response(
        self,
        response_text: str,
        retrieved_memories: List[Dict[str, object]],
        query_text: str,
        session_id: str,
        query_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> CitationLog:
        """Parse an LLM response and create a CitationLog.

        Args:
            response_text: Full LLM response text.
            retrieved_memories: List of dicts with at least "id" and "score" keys.
            query_text: The original user query.
            session_id: Current session identifier.
            query_id: Optional query ID (auto-generated if not provided).
            timestamp: Optional timestamp (defaults to now).

        Returns:
            A CitationLog with parsed citation information.
        """
        retrieved_ids = [m["id"] for m in retrieved_memories]
        retrieval_scores = {m["id"]: float(m.get("score", 0.0)) for m in retrieved_memories}

        # Try the summary-line parser first, fall back to inline parsing on failure
        cited_ids = self._extract_citations_summary(response_text)
        if cited_ids is None:
            cited_ids = self._extract_citations_inline(response_text)

        # Hallucination filtering: keep only IDs that were actually retrieved,
        # preventing LLM-invented IDs from entering the graph
        cited_ids = self._validate_citations(cited_ids, retrieved_ids)

        # Deduplicate while preserving order (citation order may carry analytic value)
        seen = set()
        unique_cited = []
        for cid in cited_ids:
            if cid not in seen:
                seen.add(cid)
                unique_cited.append(cid)

        return CitationLog(
            log_id=str(uuid.uuid4()),
            query_id=query_id or str(uuid.uuid4()),
            query_text=query_text,
            timestamp=timestamp or datetime.now(),
            session_id=session_id,
            memory_ids_retrieved=retrieved_ids,
            retrieval_scores=retrieval_scores,
            memory_ids_cited=unique_cited,
            response_text=response_text,
        )

    def _extract_citations_summary(self, text: str) -> Optional[List[str]]:
        """Try to extract from CITATIONS: [...] summary line."""
        match = self.CITATION_SUMMARY_RE.search(text)
        if not match:
            return None  # No summary line found → return None to trigger the fallback
        raw = match.group(1).strip()
        if not raw:
            return []  # Summary line found but empty → no citations
        # Parse comma-separated IDs, stripping whitespace and brackets
        ids = []
        for part in raw.split(","):
            part = part.strip().strip("[]").strip()
            if part:
                # Lowercase normalization: LLM may output Mem_001, MEM_001, etc.
                part = part.lower()
                # Ensure the mem_ prefix: the LLM sometimes emits only the numeric part
                if not part.startswith("mem_"):
                    part = f"mem_{part}"
                ids.append(part)
        return ids

    def _extract_citations_inline(self, text: str) -> List[str]:
        """Fallback: regex scan for [mem_XXX] inline patterns."""
        return self.INLINE_CITATION_RE.findall(text)

    def _validate_citations(
        self, cited_ids: List[str], retrieved_ids: List[str]
    ) -> List[str]:
        """Filter cited IDs to only those in the retrieved set.

        Prevents hallucinated memory IDs from entering the graph.
        """
        # Key safety measure: only IDs present in the retrieval results are allowed into the citation record.
        # This prevents LLM-hallucinated IDs from creating spurious co-citation edges in the graph.
        retrieved_set = set(retrieved_ids)
        return [cid for cid in cited_ids if cid in retrieved_set]
