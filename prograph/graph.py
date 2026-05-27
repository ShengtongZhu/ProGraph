"""Memory Association Graph: the core data structure of CAM.

Builds and maintains a co-occurrence graph from LLM behavior.
Supports two graph types:
  - citation: edges from co-citation (memories cited together)
  - co_retrieval: edges from co-retrieval (memories retrieved together)

Five layers of operations:
  1. Incremental update (from CitationLog)
  2. Association strength (Jaccard / PMI)
  3. Neighbor query (adjacency-list accelerated)
  4. Utility signal (citation_rate)
  5. Lifecycle maintenance (merge candidates, remove/merge nodes)
"""

# ============================================================================
# MemoryAssociationGraph —— core data structure of CAM (paper §3.4, §4)
# ============================================================================
# This is the core contribution of the CAM paper: automatically building a
# memory association network from the LLM's citation behavior.
#
# Five-layer architecture (bottom to top):
#   Layer 1 - Incremental update: update co-occurrence counts and edges from each CitationLog after a QA
#   Layer 2 - Association strength: Jaccard / PMI quantify the strength between two memories
#   Layer 3 - Neighbor query: adjacency-list queries with O(deg(v)) complexity
#   Layer 4 - Utility signal: citation_rate = cite_count / retrieve_count
#   Layer 5 - Lifecycle maintenance: merge candidate detection, node removal/merging
#
# Differences between graph types (paper §5 ablations):
#   - citation graph: only edges between memories actually cited by the LLM (clean signal, but sparse)
#   - co_retrieval graph: edges between all retrieved memories (richer, but noisier)
# ============================================================================

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

from prograph.models import CitationLog, EdgeData


def _edge_key(a: str, b: str) -> Tuple[str, str]:
    """Canonical edge key: sorted tuple ensures (A,B) == (B,A)."""
    # Undirected graph: the sorted tuple ensures (A,B) and (B,A) map to the same edge
    return (min(a, b), max(a, b))


class MemoryAssociationGraph:
    """Co-occurrence graph over memory entries.

    Nodes are memory IDs (str). An undirected weighted edge between two
    memories means they have co-occurred (cited together or retrieved together).
    Edge weight (Jaccard or PMI) reflects association strength.
    """

    def __init__(self, graph_type: str = "citation") -> None:
        self.graph_type = graph_type  # "citation" or "co_retrieval"
        self.edges: Dict[Tuple[str, str], EdgeData] = {}    # Edge data (keyed by sorted node pair)
        self.adj: Dict[str, Set[str]] = defaultdict(set)     # Adjacency list (speeds up neighbor queries)
        self.node_cite_count: Dict[str, int] = defaultdict(int)     # Number of times each node has been cited
        self.node_retrieve_count: Dict[str, int] = defaultdict(int) # Number of times each node has been retrieved
        self.total_logs: int = 0  # Total CitationLog count (used as the PMI denominator)

    # ─── Layer 1: Incremental Update ───

    def _update_counts(self, log: CitationLog) -> None:
        """Update node cite/retrieve counts from a CitationLog."""
        self.total_logs += 1
        for mem_id in log.memory_ids_retrieved:
            self.node_retrieve_count[mem_id] += 1
        for mem_id in log.memory_ids_cited:
            self.node_cite_count[mem_id] += 1

    def _update_edges(
        self, ids: List[str], timestamp: datetime, session_id: str
    ) -> None:
        """Build co-occurrence edges from all C(K,2) pairs in ids."""
        # For K IDs, enumerate all C(K,2) pairs and build a co-occurrence edge per pair
        # Edge data records: co-occurrence count, first/last seen time, and the set of cross-session occurrences
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                key = _edge_key(a, b)
                if key not in self.edges:
                    self.edges[key] = EdgeData(
                        mem_a=key[0],
                        mem_b=key[1],
                        co_cite_count=0,
                        first_seen=timestamp,
                        sessions=set(),
                    )
                    self.adj[a].add(b)
                    self.adj[b].add(a)
                edge = self.edges[key]
                edge.co_cite_count += 1
                edge.last_seen = timestamp
                edge.sessions.add(session_id)

    def update_from_log(self, log: CitationLog) -> None:
        """Update from citation log: co-citation edges (original API)."""
        self._update_counts(log)
        self._update_edges(log.memory_ids_cited, log.timestamp, log.session_id)

    def update_from_co_retrieval(self, log: CitationLog) -> None:
        """Update from citation log: co-retrieval edges (all retrieved pairs)."""
        self._update_counts(log)
        self._update_edges(
            log.memory_ids_retrieved, log.timestamp, log.session_id
        )

    # ─── Layer 2: Association Strength ───

    def jaccard(self, a: str, b: str) -> float:
        """Jaccard coefficient: normalized co-occurrence strength.

        For citation graph: J = co_cite / (cite_A + cite_B - co_cite)
        For co-retrieval graph: J = co_retrieve / (retrieve_A + retrieve_B - co_retrieve)
        """
        key = _edge_key(a, b)
        if key not in self.edges:
            return 0.0
        co = self.edges[key].co_cite_count
        # The Jaccard denominator depends on graph_type:
        #   citation graph → use cite_count (only counts citation occurrences)
        #   co_retrieval graph → use retrieve_count (counts all retrieval occurrences)
        # This keeps the denominator in the same semantic space as the numerator
        if self.graph_type == "co_retrieval":
            union = (
                self.node_retrieve_count[a]
                + self.node_retrieve_count[b]
                - co
            )
        else:
            union = self.node_cite_count[a] + self.node_cite_count[b] - co
        return co / union if union > 0 else 0.0

    def pmi(self, a: str, b: str) -> float:
        """Positive PMI: sensitive to rare but exclusive co-occurrences."""
        # PMI (pointwise mutual information) is more sensitive to rare but exclusive co-occurrences
        # Use max(0, ...) to clip negative values (Positive PMI) and avoid interference from negative associations
        key = _edge_key(a, b)
        if key not in self.edges:
            return 0.0
        co = self.edges[key].co_cite_count
        if self.total_logs == 0:
            return 0.0
        if self.graph_type == "co_retrieval":
            pa = self.node_retrieve_count[a] / self.total_logs
            pb = self.node_retrieve_count[b] / self.total_logs
        else:
            pa = self.node_cite_count[a] / self.total_logs
            pb = self.node_cite_count[b] / self.total_logs
        pab = co / self.total_logs
        if pa * pb == 0:
            return 0.0
        return max(0.0, math.log(pab / (pa * pb)))

    # ─── Layer 3: Neighbor Query ───

    def get_neighbors(
        self,
        mem_id: str,
        metric: str = "jaccard",
        min_strength: float = 0.1,
        max_neighbors: int = 10,
    ) -> List[Tuple[str, float]]:
        """Get neighbors sorted by association strength descending.

        O(deg(v)) via adjacency list, not O(|E|).
        """
        # Adjacency-list query, complexity O(deg(v)), rather than scanning all edges O(|E|)
        # This matters for large graphs: with 100k edges but only 5 neighbors for a node, we only check 5
        if mem_id not in self.adj:
            return []
        score_fn = self.jaccard if metric == "jaccard" else self.pmi
        neighbors = []
        for other in self.adj[mem_id]:
            strength = score_fn(mem_id, other)
            if strength >= min_strength:
                neighbors.append((other, strength))
        neighbors.sort(key=lambda x: -x[1])
        return neighbors[:max_neighbors]

    # ─── Layer 4: Utility Signal ───

    def citation_rate(self, mem_id: str) -> float:
        """citation_rate = cited / retrieved.

        Returns 0.0 if the memory has never been retrieved (cold start).
        """
        # Meaning of citation_rate (paper §4.2):
        #   A memory retrieved 10 times and cited by the LLM 7 times → citation_rate = 0.7
        #   High citation_rate means the memory is "useful" (actually adopted after retrieval)
        #   Low citation_rate means the memory is semantically related but unhelpful for answering
        # Cold-start handling: never-retrieved memories return 0.0
        retrieved = self.node_retrieve_count.get(mem_id, 0)
        if retrieved == 0:
            return 0.0
        cited = self.node_cite_count.get(mem_id, 0)
        return cited / retrieved

    # ─── Layer 5: Lifecycle Maintenance ───

    def merge_candidates(
        self,
        min_jaccard: float = 0.6,
        min_co_cite: int = 3,
        min_sessions: int = 2,
    ) -> List[Tuple[str, str, float]]:
        """Find merge candidate pairs: high co-occurrence + cross-session."""
        # Merge-candidate conditions: Jaccard >= 0.6 AND co-occurrence count >= 3 AND across at least 2 sessions
        # The cross-session requirement avoids spurious merges caused by a single accidental co-occurrence
        candidates = []
        for key, edge in self.edges.items():
            if (
                edge.co_cite_count >= min_co_cite
                and len(edge.sessions) >= min_sessions
            ):
                j = self.jaccard(edge.mem_a, edge.mem_b)
                if j >= min_jaccard:
                    candidates.append((edge.mem_a, edge.mem_b, j))
        candidates.sort(key=lambda x: -x[2])
        return candidates

    def remove_node(self, mem_id: str) -> None:
        """Remove a memory node and all its edges."""
        if mem_id not in self.adj:
            self.node_cite_count.pop(mem_id, None)
            self.node_retrieve_count.pop(mem_id, None)
            return
        for other in list(self.adj[mem_id]):
            key = _edge_key(mem_id, other)
            self.edges.pop(key, None)
            self.adj[other].discard(mem_id)
        del self.adj[mem_id]
        self.node_cite_count.pop(mem_id, None)
        self.node_retrieve_count.pop(mem_id, None)

    def merge_nodes(self, keep_id: str, remove_id: str) -> None:
        """Merge remove_id into keep_id: transfer all edges, then delete."""
        if keep_id == remove_id:
            return

        if remove_id not in self.adj:
            # remove_id has no edges; just transfer counts
            self.node_cite_count[keep_id] += self.node_cite_count.get(
                remove_id, 0
            )
            self.node_retrieve_count[keep_id] += self.node_retrieve_count.get(
                remove_id, 0
            )
            self.node_cite_count.pop(remove_id, None)
            self.node_retrieve_count.pop(remove_id, None)
            return

        # Inherit cite/retrieve counts from the merged node
        self.node_cite_count[keep_id] += self.node_cite_count.get(remove_id, 0)
        self.node_retrieve_count[keep_id] += self.node_retrieve_count.get(
            remove_id, 0
        )

        # Transfer each edge of remove_id to keep_id
        for other in list(self.adj[remove_id]):
            if other == keep_id:
                continue
            old_key = _edge_key(remove_id, other)
            old_edge = self.edges.get(old_key)
            if old_edge is None:
                continue
            new_key = _edge_key(keep_id, other)
            if new_key in self.edges:
                # keep_id already has an edge to other → merge: take max of co_cite_count (not sum)
                # Why max instead of sum: after merging two memories, their original co-occurrences may
                # come from the same QA event; simply adding inflates association strength. Taking max
                # is a conservative but safe merge strategy.
                existing = self.edges[new_key]
                existing.co_cite_count = max(
                    existing.co_cite_count, old_edge.co_cite_count
                )
                existing.first_seen = min(existing.first_seen, old_edge.first_seen)
                existing.last_seen = max(
                    existing.last_seen or existing.first_seen,
                    old_edge.last_seen or old_edge.first_seen,
                )
                existing.sessions |= old_edge.sessions
            else:
                self.edges[new_key] = EdgeData(
                    mem_a=new_key[0],
                    mem_b=new_key[1],
                    co_cite_count=old_edge.co_cite_count,
                    first_seen=old_edge.first_seen,
                    last_seen=old_edge.last_seen,
                    sessions=old_edge.sessions.copy(),
                )
                self.adj[keep_id].add(other)
                self.adj[other].add(keep_id)

        self.remove_node(remove_id)

    # ─── Convenience ───

    @property
    def node_count(self) -> int:
        """Number of nodes that have at least one edge or count."""
        nodes = set(self.adj.keys())
        nodes |= set(self.node_cite_count.keys())
        nodes |= set(self.node_retrieve_count.keys())
        return len(nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def has_edge(self, a: str, b: str) -> bool:
        return _edge_key(a, b) in self.edges

    def get_edge(self, a: str, b: str) -> Optional[EdgeData]:
        return self.edges.get(_edge_key(a, b))
