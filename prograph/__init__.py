"""ProGraph: Profile-Graph Memory for LLM Agents.

Implicit cross-entity traversal through narrative profiles.
See README and the accompanying paper for details.
"""

__version__ = "0.1.0"

from prograph.models import (
    CitationLog,
    EdgeData,
    GraphCandidate,
    RetrievalResult,
)
from prograph.graph import MemoryAssociationGraph
from prograph.tracker import CitationTracker
from prograph.retrieval import graph_augmented_retrieval, citation_rate_reranking
from prograph.extraction import (
    extract_memories,
    decide_memory_actions,
    find_similar_memories,
)
from prograph.metrics import (
    bleu1,
    compute_all_metrics,
    meteor,
    rouge2,
    rouge_l,
    sbert_similarity,
    token_f1,
)
from prograph.data.locomo_loader import get_answerable_qas
from prograph.judge import llm_judge
from prograph.eval_orchestrator import (
    EvalOrchestrator,
    ExperimentResult,
    QAResult,
    SessionResult,
)
from prograph.runners.base import BaseRunner, make_llm_client, make_embed_fn
from prograph.runners.prograph_runner import ProGraphRunner

# NOTE: Mem0Runner and AmemRunner require heavy external deps (mem0, agentic_memory)
# that may not be installed. Import them explicitly when needed:
#   from prograph.runners.mem0_runner import Mem0Runner
#   from prograph.runners.amem_runner import AmemRunner

__all__ = [
    # models
    "CitationLog",
    "EdgeData",
    "GraphCandidate",
    "RetrievalResult",
    # graph
    "MemoryAssociationGraph",
    # tracker
    "CitationTracker",
    # retrieval
    "graph_augmented_retrieval",
    "citation_rate_reranking",
    # extraction
    "extract_memories",
    "decide_memory_actions",
    "find_similar_memories",
    # metrics
    "bleu1",
    "compute_all_metrics",
    "meteor",
    "rouge2",
    "rouge_l",
    "sbert_similarity",
    "token_f1",
    # evaluator (data helpers)
    "llm_judge",
    "get_answerable_qas",
    # eval_orchestrator
    "EvalOrchestrator",
    "ExperimentResult",
    "QAResult",
    "SessionResult",
    # runners
    "BaseRunner",
    "make_llm_client",
    "make_embed_fn",
    "ProGraphRunner",
]
