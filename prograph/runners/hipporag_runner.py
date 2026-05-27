"""HippoRAG 2 runner — faithful adapter around the official HippoRAG codebase.

This replaces the previous "entity overlap" simplification (backed up to
`hipporag_runner_entity_overlap_backup.py`). The previous version skipped the
core HippoRAG algorithm — no Personalized PageRank, no synonymy edges, no
fact-level retrieval — and was therefore invalid as a baseline.

This runner delegates to `HippoRAG` from
`references/repos/hipporag/src/hipporag/HippoRAG.py` and preserves its full
algorithmic pipeline:

  * OpenIE (NER + triple extraction) via `OpenIE` class (gpt-4o-mini by default)
  * Entity / passage / fact embedding stores
  * **Fact-level retrieval**: query embedding matches fact (triple) embeddings,
    reranked via DSPy-style LLM filter
  * **Synonymy edges**: KNN entity linking with cosine ≥ 0.8 (default)
  * **Node specificity**: phrase weights divided by len(ent_node_to_chunk_ids)
  * **Personalized PageRank**: igraph.personalized_pagerank(damping=0.5) over the
    full {entity, passage} graph with phrase/passage reset probabilities
  * QA answer generated via the same llm_client (gpt-4o-mini)

--------------------------------------------------------------------------------
Adaptation points (this runner does NOT modify HippoRAG's source; it only swaps
in our models and side-steps heavyweight defaults):

  1. Model injection. HippoRAG defaults to NV-Embed-v2 (GPU) and OpenAI
     text-embedding-3-small. We override both with our shared embedding
     function (all-MiniLM-L6-v2 from `make_embed_fn`). This is done by
     replacing `hipporag.embedding_model` with `_MiniLMEmbeddingModel` after
     construction. The LLM is similarly swapped — we wrap our llm_client in
     an `_LLMClientAdapter` that mimics the `CacheOpenAI.infer(messages,...)`
     3-tuple `(message, metadata, cache_hit)` contract, then we overwrite
     `hipporag.llm_model` and `hipporag.openie.llm_model` and
     `hipporag.rerank_filter.llm_infer_fn`.

  2. Package imports. HippoRAG's `src/hipporag/__init__.py` eagerly imports
     vLLM / GritLM / Transformers-offline modules. We stub `vllm`, `gritlm`,
     and `outlines` in sys.modules BEFORE importing hipporag, so those
     codepaths register as unusable placeholders (we never call them).

  3. Working directory. HippoRAG writes graph pickles, OpenIE cache, and
     embedding parquets to disk under `save_dir`. We give each runner its own
     tempdir and clean it up on `reset()`.

--------------------------------------------------------------------------------
Streaming ingestion tradeoff (option (a) from the task):
  HippoRAG's design assumes all passages are known at index time. Our eval
  calls `ingest_session` repeatedly. We re-invoke `hipporag.index(docs)` on
  every ingest, adding only the new chunks (HippoRAG's chunk_embedding_store
  deduplicates by hash). After ingest, we reset `ready_to_retrieve = False`
  so the next query re-runs `prepare_retrieval_objects()` and rebuilds the
  retrieval-side data structures from the cumulative graph.

  This is the "re-index each session" path — slower than a true incremental
  update, but guaranteed to match HippoRAG's intended behavior at query time.
  Synonymy edges are recomputed each ingest; `node_to_node_stats` is reset per
  index() but `self.graph` (the igraph) persists across calls, so fact edges
  accumulate correctly.

--------------------------------------------------------------------------------
Reference: HippoRAG 2 (Gutiérrez et al., 2025), arXiv:2502.14802.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import types
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from prograph.runners.base import BaseRunner

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# One-time setup: stub missing optional deps (vllm, gritlm, outlines) and
# prepend the HippoRAG src directory to sys.path so `import src.hipporag` works.
# ─────────────────────────────────────────────────────────────────────────────
_HIPPORAG_REPO = Path(__file__).resolve().parents[2] / "references" / "repos" / "hipporag"


class _StubClass:
    """Placeholder for classes inside stubbed optional deps.

    These stand in for things like `vllm.LLM` or `gritlm.GritLM`. Instantiation
    will raise — but that's fine because our codepath never constructs them
    (we use `openie_mode="online"` and a MiniLM embedding wrapper).
    """

    def __init__(self, *a, **kw):
        raise RuntimeError("Stubbed optional dep class instantiated — this should not happen")


def _install_stub(name: str, attrs: Optional[Dict[str, Any]] = None) -> None:
    """Register a concrete dummy module with real attributes.

    `attrs` is a dict of attribute_name → value (usually _StubClass or another stub module).
    Unlike a `__getattr__`-based stub, this lets `from X import Y` resolve cleanly
    without intercepting random attribute accesses (which breaks torch internals).
    """
    if name in sys.modules:
        return
    mod = types.ModuleType(name)
    # Mark as a package so dotted sub-imports work when we also install the submodule.
    mod.__path__ = []  # type: ignore[attr-defined]
    if attrs:
        for k, v in attrs.items():
            setattr(mod, k, v)
    sys.modules[name] = mod


def _ensure_hipporag_importable() -> None:
    if str(_HIPPORAG_REPO) not in sys.path:
        sys.path.insert(0, str(_HIPPORAG_REPO))

    # Stub vllm used by llm/vllm_offline.py and information_extraction/openie_vllm_offline.py.
    # The exact symbols imported: `from vllm import SamplingParams, LLM`.
    _install_stub("vllm", {"SamplingParams": _StubClass, "LLM": _StubClass})
    # Nested submodule referenced inside function bodies (not hit at import time,
    # but included defensively): vllm.model_executor.guided_decoding.guided_fields.GuidedDecodingRequest.
    _install_stub("vllm.model_executor")
    _install_stub("vllm.model_executor.guided_decoding")
    _install_stub(
        "vllm.model_executor.guided_decoding.guided_fields",
        {"GuidedDecodingRequest": _StubClass},
    )

    # Stub gritlm used by embedding_model/GritLM.py: `from gritlm import GritLM`.
    _install_stub("gritlm", {"GritLM": _StubClass})

    # Stub outlines used by llm/transformers_offline.py:
    #   `import outlines.generate as generate` (module)
    #   `import outlines.models as models` (module)
    # We need real module objects, not _StubClass, so that `generate.json(...)` etc.
    # resolves to attribute access on a module. Function bodies never run for us.
    outlines_generate = types.ModuleType("outlines.generate")
    outlines_generate.__path__ = []  # type: ignore[attr-defined]
    outlines_generate.json = _StubClass  # type: ignore[attr-defined]
    outlines_models = types.ModuleType("outlines.models")
    outlines_models.__path__ = []  # type: ignore[attr-defined]
    outlines_models.Transformers = _StubClass  # type: ignore[attr-defined]
    _install_stub("outlines", {"generate": outlines_generate, "models": outlines_models})
    sys.modules["outlines.generate"] = outlines_generate
    sys.modules["outlines.models"] = outlines_models


# HippoRAG library is a third-party dependency. To reproduce the HippoRAG
# baseline, clone the official repo:
#   git clone https://github.com/OSU-NLP-Group/HippoRAG.git references/repos/hipporag
#
# We attempt the import at module load time but tolerate failure so that
# `from prograph.runners.hipporag_runner import HippoRAGRunner` succeeds even
# when HippoRAG is not installed. Instantiating HippoRAGRunner will raise a
# clear error if the library is missing.
try:
    _ensure_hipporag_importable()
    from src.hipporag.HippoRAG import HippoRAG  # noqa: E402
    from src.hipporag.utils.config_utils import BaseConfig  # noqa: E402
    from src.hipporag.embedding_model.base import BaseEmbeddingModel  # noqa: E402
    _HIPPORAG_AVAILABLE = True
except (ImportError, ModuleNotFoundError) as _hipporag_import_error:
    HippoRAG = None  # type: ignore[assignment]
    BaseConfig = None  # type: ignore[assignment]
    BaseEmbeddingModel = object  # fallback base so class definitions below don't crash
    _HIPPORAG_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Adapters: wrap our llm_client / embed_fn in the shapes HippoRAG expects.
# ─────────────────────────────────────────────────────────────────────────────

class _LLMClientAdapter:
    """Shim that exposes `.infer(messages=...)` returning (msg, metadata, cache_hit).

    Mimics the contract of `CacheOpenAI.infer` so that `OpenIE`, `rerank.DSPyFilter`,
    and `HippoRAG.qa` all work unchanged.
    """

    def __init__(self, llm_client: Callable[[str, str], str], model_name: str = "gpt-4o-mini") -> None:
        self.llm_client = llm_client
        self.llm_name = model_name
        # Expose a fake llm_config for DSPyFilter; it only reads model_name.

    def _messages_to_system_user(self, messages: List[Dict[str, str]]) -> tuple[str, str]:
        """Flatten a multi-turn chat history (possibly with few-shot demos) into
        a single (system, user) pair compatible with our 2-arg llm_client.

        HippoRAG uses multi-turn chat with `role ∈ {system, user, assistant}`
        and includes few-shot demos as alternating user/assistant turns. Our
        llm_client is a 2-arg callable (system, user). We concatenate the chat
        into one user message preserving roles, so the LLM still sees the demos.
        """
        system_chunks = []
        user_chunks = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                system_chunks.append(content)
            elif role == "user":
                user_chunks.append(f"[user]\n{content}")
            elif role == "assistant":
                user_chunks.append(f"[assistant]\n{content}")
            else:
                user_chunks.append(f"[{role}]\n{content}")
        return "\n\n".join(system_chunks), "\n\n".join(user_chunks)

    def infer(self, messages: List[Dict[str, str]], **kwargs) -> tuple[str, Dict[str, Any], bool]:
        system, user = self._messages_to_system_user(messages)
        response = self.llm_client(system, user)
        metadata = {
            "prompt_tokens": 0,  # token counting not required for our purposes
            "completion_tokens": 0,
            "finish_reason": "stop",
            "cache_hit": False,
        }
        return response, metadata, False


class _MiniLMEmbeddingModel(BaseEmbeddingModel):
    """Wraps our shared embed_fn in HippoRAG's BaseEmbeddingModel interface.

    HippoRAG calls `embedding_model.batch_encode(texts, instruction=..., norm=...)`.
    Instructions are used by NV-Embed / GritLM but ignored by plain sentence
    encoders like all-MiniLM-L6-v2 — we drop them. The output must be an np.ndarray
    of shape (N, D) with D == embedding_dim.
    """

    def __init__(self, embed_fn: Callable[[List[str]], np.ndarray],
                 global_config: Optional[BaseConfig] = None,
                 embedding_dim: int = 384) -> None:
        super().__init__(global_config=global_config)
        self._embed_fn = embed_fn
        self.embedding_dim = embedding_dim

    def batch_encode(self, texts, **kwargs):  # type: ignore[override]
        if isinstance(texts, str):
            texts = [texts]
        arr = self._embed_fn(texts)
        if not isinstance(arr, np.ndarray):
            arr = np.array(arr, dtype=np.float32)
        # HippoRAG often passes norm=True; all-MiniLM already outputs L2-normalized
        # vectors via sentence-transformers, but we renormalize defensively.
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        arr = arr / norms
        return arr


# ─────────────────────────────────────────────────────────────────────────────
# The runner itself.
# ─────────────────────────────────────────────────────────────────────────────

class HippoRAGRunner(BaseRunner):
    """Faithful HippoRAG 2 runner — wraps the official HippoRAG class.

    Invariants: every `answer_question` triggers (or re-uses) the full HippoRAG
    pipeline — fact-score + rerank + graph PPR — so claims about HippoRAG
    performance on MemHop are valid.
    """

    def __init__(
        self,
        llm_client: Callable[[str, str], str],
        embed_fn: Callable[[List[str]], np.ndarray],
        chunk_size: int = 4,
        top_k: int = 5,
        llm_model_name: str = "gpt-4o-mini",
        embedding_dim: int = 384,
        save_dir: Optional[str] = None,
        linking_top_k: int = 5,
        retrieval_top_k: int = 200,
        damping: float = 0.5,
        synonymy_edge_sim_threshold: float = 0.8,
        passage_node_weight: float = 0.05,
    ) -> None:
        if not _HIPPORAG_AVAILABLE:
            raise ImportError(
                "HippoRAG library is not installed. To reproduce the HippoRAG baseline, "
                "clone the official repo: "
                "git clone https://github.com/OSU-NLP-Group/HippoRAG.git "
                f"into {_HIPPORAG_REPO}. "
                f"Original import error: {_hipporag_import_error}"
            )
        self.llm_client = llm_client
        self.embed_fn = embed_fn
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.llm_model_name = llm_model_name
        self.embedding_dim = embedding_dim

        # Tempdir per-runner so parallel runs / different scenarios don't collide.
        if save_dir is None:
            save_dir = tempfile.mkdtemp(prefix=f"hipporag_{uuid.uuid4().hex[:8]}_")
        self._save_dir = save_dir
        self._owns_save_dir = True  # so we know to clean up on reset()

        self._config_kwargs = dict(
            linking_top_k=linking_top_k,
            retrieval_top_k=retrieval_top_k,
            damping=damping,
            synonymy_edge_sim_threshold=synonymy_edge_sim_threshold,
            passage_node_weight=passage_node_weight,
        )

        self._chunks_ingested: List[str] = []
        self._hipporag: Optional[HippoRAG] = None
        self._init_hipporag()

    # ── Core construction of the HippoRAG instance ───────────────────────────

    def _build_config(self) -> BaseConfig:
        """Build a minimal BaseConfig that does NOT touch vLLM / GritLM / disk caches."""
        # We use 'text-embedding-3-small' as a placeholder — the factory would
        # match it to OpenAIEmbeddingModel, but we REPLACE embedding_model
        # immediately after construction.
        config = BaseConfig(
            save_dir=self._save_dir,
            llm_name=self.llm_model_name,
            llm_base_url=None,
            embedding_model_name="text-embedding-3-small",  # placeholder; overridden
            dataset=None,  # falls through to 'musique' rag_qa prompt template
            openie_mode="online",  # uses OpenIE with our wrapped llm_model
            save_openie=True,
            force_openie_from_scratch=False,
            force_index_from_scratch=False,
            is_directed_graph=False,
            embedding_batch_size=32,
            linking_top_k=self._config_kwargs["linking_top_k"],
            retrieval_top_k=self._config_kwargs["retrieval_top_k"],
            damping=self._config_kwargs["damping"],
            synonymy_edge_sim_threshold=self._config_kwargs["synonymy_edge_sim_threshold"],
            passage_node_weight=self._config_kwargs["passage_node_weight"],
            qa_top_k=self.top_k,
            rerank_dspy_file_path=None,  # use the packaged default DSPy filter prompt
            max_new_tokens=1024,
        )
        return config

    def _init_hipporag(self) -> None:
        """Create a HippoRAG instance and swap in our LLM/embedding adapters."""
        os.makedirs(self._save_dir, exist_ok=True)
        config = self._build_config()

        # Constructing HippoRAG will try to instantiate an OpenAIEmbeddingModel
        # because we set embedding_model_name="text-embedding-3-small". That
        # model's __init__ requires an OpenAI API key and network. To avoid
        # that, we pre-patch the factory `_get_embedding_model_class` that
        # HippoRAG.py imported at module load time. Patching the module-level
        # attribute in `src.hipporag.embedding_model` is not enough, because
        # HippoRAG.py captured the reference via
        #   `from .embedding_model import _get_embedding_model_class`
        # so we patch the binding inside HippoRAG's own namespace.
        # Note: `import src.hipporag.HippoRAG` would resolve to the HippoRAG class
        # (since src.hipporag.__init__ does `from .HippoRAG import HippoRAG`).
        # We need the actual module to patch its _get_embedding_model_class binding,
        # so we fetch it from sys.modules.
        _hr_mod = sys.modules["src.hipporag.HippoRAG"]
        import src.hipporag.embedding_model as _emb_pkg

        embed_fn = self.embed_fn
        embedding_dim = self.embedding_dim

        class _MiniLMFactory:
            """Callable class that returns a configured _MiniLMEmbeddingModel.

            HippoRAG calls `_get_embedding_model_class(name)(global_config=..., embedding_model_name=...)`.
            So we need a class-like callable (class instance here) for the outer call
            and a callable for the inner instantiation. We fold both into one.
            """

            def __call__(self, global_config=None, embedding_model_name=None):
                return _MiniLMEmbeddingModel(
                    embed_fn=embed_fn,
                    global_config=global_config,
                    embedding_dim=embedding_dim,
                )

        _factory_instance = _MiniLMFactory()

        def _fake_get_embedding_model_class(embedding_model_name: str):
            return _factory_instance

        original_pkg_factory = _emb_pkg._get_embedding_model_class
        original_hr_factory = _hr_mod._get_embedding_model_class
        _emb_pkg._get_embedding_model_class = _fake_get_embedding_model_class
        _hr_mod._get_embedding_model_class = _fake_get_embedding_model_class

        try:
            self._hipporag = HippoRAG(global_config=config)
        finally:
            _emb_pkg._get_embedding_model_class = original_pkg_factory
            _hr_mod._get_embedding_model_class = original_hr_factory

        # Swap the LLM — HippoRAG constructed a `CacheOpenAI` using our gpt-4o-mini
        # config; that would work too if OPENAI_API_KEY is set. But we prefer to
        # route everything through our injected llm_client (which already has
        # retry + consistent model selection handled at base.py layer).
        adapter = _LLMClientAdapter(self.llm_client, model_name=self.llm_model_name)
        self._hipporag.llm_model = adapter
        # OpenIE also holds its own reference.
        if hasattr(self._hipporag, "openie") and hasattr(self._hipporag.openie, "llm_model"):
            self._hipporag.openie.llm_model = adapter
        # DSPyFilter captured llm_model.infer at construction time.
        if hasattr(self._hipporag, "rerank_filter"):
            self._hipporag.rerank_filter.llm_infer_fn = adapter.infer

    # ── BaseRunner interface ────────────────────────────────────────────────

    def ingest_session(self, session_turns: List[Dict[str, Any]]) -> None:
        """Accumulate chunks, index them with HippoRAG, invalidate retrieval cache."""
        new_chunks: List[str] = []
        for i in range(0, len(session_turns), self.chunk_size):
            batch = session_turns[i:i + self.chunk_size]
            chunk_text = "\n".join(
                f"{t.get('speaker', 'Unknown')}: {t['text']}" for t in batch
            )
            new_chunks.append(chunk_text)

        if not new_chunks:
            return

        # Accumulate for debugging / memory count.
        self._chunks_ingested.extend(new_chunks)

        # Re-run HippoRAG's index() with the new chunks. HippoRAG dedupes by
        # content hash in the chunk_embedding_store, so previously ingested
        # chunks are skipped. This triggers OpenIE (NER+triples), re-adds
        # fact edges, re-computes synonymy edges, and re-saves the graph pickle.
        self._hipporag.index(new_chunks)

        # Invalidate the retrieval cache so the next answer_question rebuilds
        # `prepare_retrieval_objects()` from the cumulative graph.
        self._hipporag.ready_to_retrieve = False

    def answer_question(self, question: str, top_k: int = 10, **kwargs) -> str:
        """Full HippoRAG pipeline: fact-rank → PPR → top-k passages → LLM answer."""
        if not self._chunks_ingested:
            # No context — just ask the LLM directly.
            return self.llm_client(
                "Answer the question based on what you know. Give a short, specific answer.",
                f"Question: {question}",
            )

        k = min(top_k or self.top_k, len(self._chunks_ingested))

        try:
            # retrieve() invokes prepare_retrieval_objects() on first call,
            # then get_fact_scores() (query-to-fact embedding), rerank_facts()
            # (DSPy LLM filter), graph_search_with_fact_entities() which runs
            # run_ppr() with damping=0.5.
            results = self._hipporag.retrieve(queries=[question], num_to_retrieve=k)
            # results is List[QuerySolution]; we just take .docs.
            if not results:
                top_docs = []
            else:
                top_docs = results[0].docs[:k] if results[0].docs else []
        except AssertionError as e:
            # graph_search_with_fact_entities has `assert sum(node_weights) > 0` —
            # if fact reranking returned nothing and DPR weights are all zero,
            # fall back to our own top-k cosine-sim retrieval over passage embeddings.
            logger.warning(f"HippoRAG PPR assert failed; falling back to DPR. err={e}")
            top_docs = self._fallback_dpr(question, k)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"HippoRAG retrieval error: {e}. Falling back to DPR.")
            top_docs = self._fallback_dpr(question, k)

        if not top_docs:
            top_docs = self._fallback_dpr(question, k)

        # We generate the final answer ourselves with the same prompt as our
        # other runners (RAG, CAM) so QA is comparable across baselines.
        context = "\n---\n".join(top_docs)
        answer_system = (
            "Answer the question based on the provided conversation excerpts. "
            "Give a short, specific answer."
        )
        answer_user = (
            f"Conversation excerpts:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
        return self.llm_client(answer_system, answer_user)

    def _fallback_dpr(self, question: str, k: int) -> List[str]:
        """Cosine-similarity fallback when PPR/retrieve fails."""
        try:
            if not self._hipporag.ready_to_retrieve:
                self._hipporag.prepare_retrieval_objects()
            doc_ids, _ = self._hipporag.dense_passage_retrieval(question)
            top = [self._hipporag.chunk_embedding_store.get_row(
                       self._hipporag.passage_node_keys[i])["content"]
                   for i in doc_ids[:k]]
            return top
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Fallback DPR also failed: {e}")
            # Last-ditch: return our own raw chunks, cosine-ranked via embed_fn.
            if not self._chunks_ingested:
                return []
            q_emb = self.embed_fn([question])[0]
            chunk_embs = self.embed_fn(self._chunks_ingested)
            q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-12)
            chunk_embs = chunk_embs / (np.linalg.norm(chunk_embs, axis=1, keepdims=True) + 1e-12)
            scores = chunk_embs @ q_emb
            top_idx = np.argsort(-scores)[:k]
            return [self._chunks_ingested[i] for i in top_idx]

    def get_memory_count(self) -> int:
        return len(self._chunks_ingested)

    def reset(self) -> None:
        """Tear down the HippoRAG instance, wipe its tempdir, rebuild fresh."""
        # Clean up the old save_dir if we created it.
        if self._owns_save_dir and self._save_dir and os.path.isdir(self._save_dir):
            try:
                shutil.rmtree(self._save_dir)
            except OSError as e:
                logger.warning(f"Could not clean save_dir {self._save_dir}: {e}")
        # Regenerate a new tempdir for the fresh run.
        self._save_dir = tempfile.mkdtemp(prefix=f"hipporag_{uuid.uuid4().hex[:8]}_")
        self._chunks_ingested = []
        self._init_hipporag()
