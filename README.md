# ProGraph: Profile-Graph Memory for LLM Agents

Open-source implementation and benchmark accompanying the paper
**"Profile-Graph Memory for LLM Agents: Implicit Cross-Entity Traversal through Narrative Profiles"**.

ProGraph is a two-layer long-term memory architecture for LLM agents that combines
(i) **profile expansion** — substring-matched traversal of entity names that
naturally appear in LLM-written profile narratives, a minimal alternative to
explicit knowledge-graph construction — and
(ii) **compression residuals** — exact dates, quantities, and named items
co-extracted with each profile update at zero extra API cost.

This repository releases:

- The ProGraph runner (`prograph/runners/prograph_runner.py`) and 6 baseline
  memory systems (Mem0, A-Mem, HippoRAG, RAG, FullContext, Oracle) used in the paper.
- The **MemHop** benchmark: 1,000 multi-hop questions at hop depths $K{=}1$ to $5$
  across 10 synthetic social-network scenarios, with per-hop evidence
  annotations (`data/memhop/`).
- Evaluation scripts for MemHop and LoCoMo, plus minimal tests.

## Installation

```bash
git clone https://github.com/ShengtongZhu/ProGraph.git
cd ProGraph
pip install -e .
# Or:  pip install -r requirements.txt
```

Set your OpenAI API key:

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Baseline extra dependencies (optional)

The core ProGraph pipeline (and the `rag`, `fullcontext`, `oracle` baselines)
only needs `requirements.txt`. Three baselines lazily import third-party code
at run time, needed only if you evaluate them:

- `mem0` — `pip install mem0ai jinja2`
- `amem` — the A-Mem authors' released code (providing the `memory_layer` package) on your `PYTHONPATH`
- `hipporag` — the official HippoRAG release (providing `src/hipporag`) on your `PYTHONPATH`

## Quickstart

Run ProGraph on MemHop scenario 1 (100 questions, ~10 min, ~$1 on `gpt-4o-mini`):

```bash
python scripts/run_memhop_eval.py --scenario 1 --systems prograph \
    --model gpt-4o-mini --output-dir ./results
```

The result is written to `./results/memhop_s01_prograph.json` with per-question
predictions, judge scores, and aggregate metrics.

## Reproducing paper results

### MemHop (bundled with this repo)

```bash
# All 10 scenarios, all 7 systems (long run — ~10 hours, ~$50 on gpt-4o-mini)
python scripts/run_memhop_eval.py --scenario all \
    --systems prograph mem0 amem hipporag rag fullcontext oracle \
    --output-dir ./results
```

The paper's `Table 2` (MemHop, accuracy by K) is reproduced by averaging the
ten per-scenario JSONs. Expected ProGraph average: **80.1%** (within ±2pp
bootstrap CI).

### LoCoMo (third-party, requires download)

LoCoMo (Maharana et al., 2024) is not bundled because of its separate license.
Download it from <https://github.com/snap-research/locomo> and place
`locomo10.json` and `locomo10_qa.json` under:

```
dataset/
├── locomo10.json
└── locomo10_qa.json
```

Then run:

```bash
python scripts/run_locomo_eval.py --conv 0 --systems prograph \
    --output-dir ./results
```

## Code structure

```
prograph-release/
├── prograph/                          # Core package
│   ├── runners/                       # Memory system implementations
│   │   ├── prograph_runner.py         # ⭐ Main: ProGraph two-layer architecture
│   │   ├── mem0_runner.py             # Baseline: Mem0
│   │   ├── amem_runner.py             # Baseline: A-Mem
│   │   ├── hipporag_runner.py         # Baseline: HippoRAG (PPR over LLM-extracted KG)
│   │   ├── rag_runner.py              # Baseline: chunk-based RAG
│   │   ├── fullcontext_runner.py      # Baseline: entire conversation in context
│   │   ├── oracle_runner.py           # Baseline: gold-evidence-only (MemHop ceiling)
│   │   └── base.py                    # BaseRunner ABC + LLM/embedding factories
│   ├── data/                          # Dataset loaders
│   │   ├── memhop_loader.py
│   │   └── locomo_loader.py
│   ├── extraction.py                  # Memory extraction utilities
│   ├── retrieval.py                   # Retrieval utilities
│   ├── eval_orchestrator.py           # Evaluation framework
│   ├── judge.py                       # LLM-as-Judge implementation
│   ├── metrics.py                     # F1, BLEU, ROUGE-L, SBERT-sim
│   └── ...
├── data/memhop/                       # MemHop benchmark (1,000 questions)
│   ├── scenarios/  (10 scenario JSONs — schemas)
│   ├── conversations/  (10 session JSONs — multi-session dialogues)
│   └── questions/  (10 QA JSONs — questions + decomposition + evidence)
├── scripts/
│   ├── run_memhop_eval.py             # Main MemHop evaluation
│   ├── run_locomo_eval.py             # LoCoMo evaluation
│   └── analyze_rescue_intersection.py # Cross-ablation analysis
└── tests/                             # Unit tests (pytest)
```

## ProGraph algorithm in one paragraph

For each session, a single LLM call per entity produces (a) an updated
**profile** (narrative summary) and (b) a set of **compression residuals**
(precision-critical facts the summary would discard). At query time, three
pure-embedding stages run before a single answer-generation call:

1. **Profile retrieval** — top-$M$ entities by cosine to the query (with a
   name-boost for entities explicitly mentioned in the query).
2. **Relevance-gated expansion** — scan retrieved profiles for substrings
   matching other registered entity names; pull in neighbours whose profiles
   clear the gate $\tau_{\text{expand}}=0.2$.
3. **Residual-augmented context** — per selected entity, append top
   query-relevant residuals as "Verified Facts".

The answer LLM receives `{profiles} + {top residuals per entity}` and produces
the answer. No explicit knowledge graph is constructed at write time.

## Citation

If you use ProGraph or MemHop in your research, please cite:

```bibtex
@article{zhu2026prograph,
  title={Profile-Graph Memory for LLM Agents: Implicit Cross-Entity Traversal through Narrative Profiles},
  author={Zhu, Shengtong},
  journal={arXiv preprint arXiv:2607.19359},
  year={2026}
}
```


## License

MIT — see [LICENSE](LICENSE).

The MemHop benchmark is fully synthetic and released under the same MIT license.
LoCoMo is a third-party dataset (Maharana et al., 2024) with its own license;
this repository does not redistribute it.

