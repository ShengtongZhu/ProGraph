"""Graph-augmented retrieval and citation-rate reranking.

Implements blueprint §9.4 (v2): reserved-slot strategy with three-factor
graph candidate scoring and cosine fallback for cold start.
"""

# ============================================================================
# Graph-augmented retrieval —— CAM's core retrieval algorithm (paper §4)
# ============================================================================
#
# [Core problem]
#   Pure cosine retrieval can only find memories semantically similar to the query.
#   But some memories, while semantically dissimilar to the query (low cosine),
#   have historically been cited alongside query-relevant memories. Graph-augmented
#   retrieval uses the co-citation graph to surface these "semantically distant but
#   functionally close" memories.
#
#   Example: query = "What are Alice's dietary restrictions?"
#     Cosine finds: "Alice prefers oat milk" (cosine=0.7)
#     Cosine misses: "Alice is lactose intolerant" (cosine=0.25, ranked 30th)
#     But the graph has a strong edge between oat milk ↔ lactose intolerant (they have
#     historically been cited together) → graph expansion pulls lactose intolerant back into top-10.
#
# [Reserved-slot strategy]
#   top_k = base_k + graph_k, e.g. 10 = 7 + 3
#   - base_k=7 results from cosine (guarantees a baseline of semantic relevance)
#   - graph_k=3 results from graph expansion (surfaces associated memories cosine missed)
#   Why not mix-and-rank? cosine and graph scores have different units; hard ranking
#   tends to either drown graph candidates or have them take over. Reserved slots
#   guarantee each side gets its quota.
#
# [5 stages]
#   Stage 1: cosine base retrieval → seed_pool (take base_k*2 = 14 candidates)
#   Stage 2: starting from the top-7 seeds, expand neighbors along co-citation edges
#           → graph_candidates (new discoveries not in seed_pool)
#           → seed_boosts (neighbors already in seed_pool; give them a bonus)
#   Stage 3: three-factor scoring on graph_candidates
#   Stage 4: assemble base_k cosine results + graph_k graph results
#   Stage 5: if graph candidates are insufficient, cosine fallback fills the rest
#
# [Three-factor scoring]
#   score = max_strength × multi_source_boost × citation_rate_weight
#   1. max_strength: maximum Jaccard association between candidate and seeds
#      → Values come from graph.get_neighbors(), essentially "how often these two memories were cited together"
#      → Jaccard = co_cite / (cite_A + cite_B - co_cite)
#   2. multi_source_boost: bonus when a candidate is linked from multiple seeds
#      → Formula: 1.0 + 0.2 × (source_count - 1)
#      → If mem_15 is pointed to by both mem_1 and mem_2, it's more likely related to the current query
#   3. citation_rate_weight: historical usefulness of the candidate
#      → citation_rate = cite_count / retrieve_count
#      → High cr = cited every time it's retrieved (LLM finds it useful)
#      → Low cr = frequently retrieved but rarely cited (LLM finds it unhelpful)
#      → Formula: score × (0.5 + 0.5 × cr), cr=0 decays to 50%, cr=1 keeps the score
#      → min_samples safeguard: skip when retrieve count < 5 to avoid small-sample noise
#
# [Deferred application of seed_boosts]
#   During graph traversal, some memories already in seed_pool turn out to be graph
#   neighbors of certain seeds → they get a bonus. But if we apply bonuses while
#   traversing, later seeds will see boosted scores, making the result depend on
#   traversal order (nondeterminism). So we collect boosts into seed_boosts dict
#   and apply them all at once after traversal.
#
# [cosine fallback cold-start handling]
#   The graph may be empty (early sessions have no citation data yet) or very sparse.
#   In that case graph_candidates may be fewer than graph_k.
#   The fallback fills the remaining slots with next-best cosine results from seed_pool.
#   This guarantees CAM is no worse than pure cosine at cold start — worst case, it
#   degrades to plain cosine retrieval.
# ============================================================================

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from prograph.graph import MemoryAssociationGraph
from prograph.models import GraphCandidate, RetrievalResult


def graph_augmented_retrieval(
    query: str,
    base_retriever: Callable[[str, int], List[Dict[str, float]]],
    assoc_graph: MemoryAssociationGraph,
    top_k: int = 10,
    base_k: int = 7,
    graph_k: int = 3,
    expansion_per_seed: int = 5,
    min_strength: float = 0.2,
    use_citation_rate: bool = True,
    min_samples: int = 5,
) -> List[RetrievalResult]:
    """Graph-augmented retrieval with reserved slots.

    Args:
        query: User query string.
        base_retriever: Callable(query, limit) -> List[{"id": str, "score": float}].
            Caller-provided cosine retrieval function returning a list of {memory_id, cosine_score}.
        assoc_graph: The co-citation association graph.
            Co-citation / co-retrieval graph; edge weights reflect historical co-occurrence of memory pairs.
        top_k: Total number of results to return.
            Final number of memories returned = base_k + graph_k.
        base_k: Slots reserved for base (cosine) retrieval.
            Slots reserved for cosine base retrieval; guarantees the semantic-relevance baseline.
        graph_k: Slots reserved for graph expansion.
            Slots reserved for graph expansion, used to surface associated memories cosine misses.
        expansion_per_seed: Max neighbors to expand per seed.
            Max graph neighbors expanded per seed. Too large introduces noise, too small misses links.
        min_strength: Minimum Jaccard threshold for neighbors.
            Minimum Jaccard threshold for graph neighbors; filters out weak associations (noise edges from accidental co-citation).
        use_citation_rate: Whether to apply citation_rate weighting.
            Ablation switch: when off, three-factor scoring degrades to two-factor (drops the historical-usefulness dimension).
        min_samples: Minimum retrieve_count before citation_rate kicks in.
            Minimum-sample safeguard for citation_rate. cr is unreliable when retrieve count is too low; skip it.

    Returns:
        List of RetrievalResult items (up to top_k).
        Each result is tagged source="base" (from cosine) or "graph" (from graph expansion).
    """
    if base_k + graph_k != top_k:
        raise ValueError(
            f"base_k ({base_k}) + graph_k ({graph_k}) must equal top_k ({top_k})"
        )

    # ═══ Stage 1: base vector retrieval ═══
    # Take base_k * 2 = 14 candidates into the seed pool.
    # Why 2x? Because in Stage 2, if a runner-up memory in the seed pool (ranked 8-14)
    # happens to be a graph neighbor of a top-7 seed, it earns a seed_boost and has a
    # chance to climb into the top-7. With only base_k candidates, this "graph signal
    # promotes a runner-up" mechanism wouldn't exist.
    base_results = base_retriever(query, base_k * 2)
    seed_pool: Dict[str, float] = {r["id"]: r["score"] for r in base_results}

    # ═══ Stage 2: graph neighbor expansion ═══
    # Take the top-base_k highest cosine-scoring memories in the seed pool as expansion roots (seeds).
    # For each seed, look up its neighbors in the co-citation graph (memories with Jaccard >= min_strength).
    seed_ids = sorted(seed_pool, key=seed_pool.get, reverse=True)[:base_k]
    graph_candidates: Dict[str, GraphCandidate] = {}  # New discoveries not in the seed pool (the core output of graph expansion)
    seed_boosts: Dict[str, float] = {}  # Extra bonuses for memories already in the seed pool (applied later)

    for seed_id in seed_ids:
        # get_neighbors returns [(neighbor_id, jaccard_strength), ...]
        # Already sorted by strength descending; returns at most expansion_per_seed entries
        neighbors = assoc_graph.get_neighbors(
            seed_id,
            min_strength=min_strength,
            max_neighbors=expansion_per_seed,
        )
        for neighbor_id, strength in neighbors:
            if neighbor_id in seed_pool:
                # Case A: neighbor is already in the seed pool (cosine also found it)
                # → Not treated as a graph candidate, but receives a small bonus as "graph also endorses it" signal
                # → Bonus = Jaccard strength × 0.1 (mild boost, won't drastically change ranks)
                # → Collected into seed_boosts; applied uniformly after traversal (to avoid traversal-order effects)
                seed_boosts[neighbor_id] = (
                    seed_boosts.get(neighbor_id, 0.0) + strength * 0.1
                )
                continue

            # Case B: neighbor not in the seed pool (cosine missed it! this is the value of graph expansion)
            # → Add to graph_candidates; later competes via three-factor scoring for the graph_k slots
            if neighbor_id not in graph_candidates:
                graph_candidates[neighbor_id] = GraphCandidate(
                    mem_id=neighbor_id,
                    max_strength=strength,
                    source_seeds=[seed_id],
                )
            # The same candidate may be linked from multiple seeds → update max strength and source list
            cand = graph_candidates[neighbor_id]
            cand.max_strength = max(cand.max_strength, strength)
            if seed_id not in cand.source_seeds:
                cand.source_seeds.append(seed_id)

    # Apply seed boosts in deferred fashion (see file header comment for why)
    for mem_id, boost in seed_boosts.items():
        seed_pool[mem_id] += boost

    # ═══ Stage 3: three-factor scoring (only for graph candidates; base results untouched) ═══
    #
    # Background: Stage 2 produced a batch of graph_candidates (memories cosine missed but the graph found).
    # Now we need to score them to decide who occupies the precious graph_k=3 slots.
    #
    # Final formula:
    #   propagated_score = max_strength × multi_source_boost × citation_rate_weight
    #
    for cand in graph_candidates.values():

        # ── Factor 1: max_strength (maximum Jaccard association with seeds) ──
        #
        # How it's computed: a candidate may be linked from multiple seeds (via different graph edges).
        # E.g. mem_15 is a neighbor of both seed_1 and seed_2:
        #   Jaccard(seed_1, mem_15) = 0.67  ← seed_1 and mem_15 have historically been cited together often
        #   Jaccard(seed_2, mem_15) = 0.33  ← seed_2 and mem_15 occasionally cited together
        #
        # Why take max instead of sum or mean?
        #   - max: "one strong association is enough" — even if only one seed strongly points to it, it's worth considering
        #   - sum: stacking weak edges could exceed a strong one, ranking "memories linked by many weak seeds"
        #          above "memories linked by one strong seed" — unreasonable
        #   - mean: linked by 3 seeds (0.67+0.33+0.10)/3=0.37 ends up lower than linked by one strong seed
        #           (0.67) — penalizes multi-source signal
        # max is the most conservative and reliable: one strong piece of evidence is enough, won't be dragged down by weak edges
        #
        # Jaccard itself (computed in graph.py):
        #   Jaccard(A, B) = co_cite_count(A,B) / (cite_count(A) + cite_count(B) - co_cite_count(A,B))
        #   Range [0, 1]; 1 = perfect co-citation (whenever A is cited, B is also cited)
        #
        score = cand.max_strength

        # ── Factor 2: multi_source_boost (multi-source bonus) ──
        #
        # When a candidate is linked from multiple seeds, that's a stronger signal:
        #   source_seeds=1 → boost=1.0 (no bonus)
        #   source_seeds=2 → boost=1.2 (+20%)
        #   source_seeds=3 → boost=1.4 (+40%)
        #
        # Intuition: query retrieves seed_1 ("Alice likes coffee") and seed_2 ("Alice goes to Blue Bottle"),
        #       and both link to mem_15 ("Alice is lactose intolerant") in the graph
        #       → two different angles converging on the same memory; it's almost certainly relevant to the query
        #
        # Why a step of 0.2? Empirical, kept gentle — multi-source gets a bonus without overwhelming strength.
        #
        multi_source_boost = 1.0 + 0.2 * (len(cand.source_seeds) - 1)
        score *= multi_source_boost

        # ── Factor 3: citation_rate weighting (historical usefulness) ──
        #
        # citation_rate = node_cite_count / node_retrieve_count
        #   = "fraction of times this memory was actually cited by the LLM after being retrieved"
        #
        # E.g. mem_15 retrieved 10 times, cited 8 times → cr = 0.8 (very useful)
        #       mem_20 retrieved 10 times, cited 1 time → cr = 0.1 (likely noise)
        #
        # Formula: score × (0.5 + 0.5 × cr)
        #   cr=1.0 → ×1.0 (cited every retrieval → full score, no decay)
        #   cr=0.5 → ×0.75 (cited half the time → mild decay)
        #   cr=0.0 → ×0.5 (never cited → decays to half, but not zero)
        #
        # Why not zero when cr=0? Low cr doesn't necessarily mean the memory is useless:
        #   - Related questions may not have been asked yet (no opportunity to be cited)
        #   - The retrieving query type may not match its value
        #   This matches Albert's "asymmetric constraint": low citation != useless; only decay, never zero out
        #
        # min_samples=5 safeguard: cr statistics are unreliable when retrieve count < 5
        #   e.g. retrieved 1 time and cited 1 time → cr=1.0 (a single coincidence, can't be trusted)
        #   In that case skip the cr weighting and keep the original score.
        #
        if use_citation_rate:
            retrieved = assoc_graph.node_retrieve_count.get(cand.mem_id, 0)
            if retrieved >= min_samples:
                cr = assoc_graph.citation_rate(cand.mem_id)
                score *= 0.5 + 0.5 * cr

        cand.propagated_score = score

    # ═══ Stage 4: assemble final results ═══
    # Base results: take top-base_k from the seed pool (with boosts applied).
    # Note: this sort uses the boosted scores, so runners-up may be promoted into the top-7.
    base_ranked = sorted(seed_pool.items(), key=lambda x: -x[1])[:base_k]
    base_ids = {mid for mid, _ in base_ranked}

    # Graph results: take top-graph_k from graph_candidates sorted by propagated_score desc.
    # Exclude those already in base_ranked (avoid duplicates).
    graph_ranked = sorted(
        graph_candidates.values(), key=lambda c: -c.propagated_score
    )
    graph_selected: List[GraphCandidate] = []
    for cand in graph_ranked:
        if cand.mem_id not in base_ids and len(graph_selected) < graph_k:
            graph_selected.append(cand)

    # ═══ Stage 5: assembly + cosine fallback ═══
    results: List[RetrievalResult] = []
    # First add base results
    for mem_id, score in base_ranked:
        results.append(RetrievalResult(mem_id=mem_id, score=score, source="base"))
    # Then add graph results
    for cand in graph_selected:
        results.append(
            RetrievalResult(
                mem_id=cand.mem_id,
                score=cand.propagated_score,
                source="graph",               # Tag the source for experiment analysis (key experiment C reports graph-slot hit rate)
                linked_from=list(cand.source_seeds),  # Record which seeds it was expanded from (for case studies)
            )
        )

    # Cosine fallback: when graph candidates are fewer than graph_k (cold start or sparse graph),
    # fill remaining slots with next-best cosine results from the seed pool (not selected into base_ranked).
    # This guarantees CAM is no worse than pure cosine in the worst case — it just degrades to full cosine top-k.
    if len(results) < top_k:
        filled_ids = {r.mem_id for r in results}
        remaining = sorted(seed_pool.items(), key=lambda x: -x[1])
        for mem_id, score in remaining:
            if mem_id not in filled_ids:
                results.append(
                    RetrievalResult(mem_id=mem_id, score=score, source="base")
                )
                filled_ids.add(mem_id)
            if len(results) >= top_k:
                break

    return results[:top_k]


# ============================================================================
# citation_rate reranking —— point-level baseline for ablation (paper §5 Config 4)
# ============================================================================
# This is the control group in the "graph-level vs point-level citation signal" experiment:
#   - Full CAM (graph-level): graph_augmented_retrieval performs neighbor expansion → can discover new memories
#   - This function (point-level): only reranks cosine results via citation_rate → can only reorder existing results
#
# Limitation of point-level signal: rerank only, no recall expansion.
#   Memories not in cosine's top-10 will never appear no matter how you rerank.
#   This is exactly the strength of CAM's graph-level signal — it can pull a memory ranked 30th in cosine into the top-10.
#
# Formula: reranked_score = base_score × (0.5 + 0.5 × citation_rate)
#   Same formula as factor 3 in graph-augmented retrieval, to enable controlled comparison.
# ============================================================================

def citation_rate_reranking(
    base_results: List[Dict[str, float]],
    assoc_graph: MemoryAssociationGraph,
    min_samples: int = 5,
) -> List[RetrievalResult]:
    """Point-level citation_rate reranking (ablation baseline).

    reranked_score = base_score × (0.5 + 0.5 × citation_rate)
    Memories with retrieve_count < min_samples keep their original score.

    Args:
        base_results: List[{"id": str, "score": float}] from base retriever.
        assoc_graph: Graph containing citation_rate data.
        min_samples: Minimum retrieves before applying cr adjustment.

    Returns:
        RetrievalResult list sorted by reranked score descending.
    """
    results: List[RetrievalResult] = []
    for r in base_results:
        mem_id = r["id"]
        base_score = r["score"]
        retrieved = assoc_graph.node_retrieve_count.get(mem_id, 0)
        if retrieved >= min_samples:
            cr = assoc_graph.citation_rate(mem_id)
            reranked = base_score * (0.5 + 0.5 * cr)
        else:
            reranked = base_score
        results.append(RetrievalResult(mem_id=mem_id, score=reranked, source="base"))
    results.sort(key=lambda r: -r.score)
    return results
