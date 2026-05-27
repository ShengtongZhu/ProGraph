#!/usr/bin/env python3
"""Evaluate memory systems on the MemHop benchmark.

Flow: for each scenario, ingest all 20 sessions → answer K-hop questions → score.

Usage:
    # Run multiple systems on scenario 1
    python scripts/run_memhop_eval.py --scenario 1 --systems prograph mem0 rag fullcontext

    # Run specific systems on all scenarios
    python scripts/run_memhop_eval.py --scenario all --systems prograph hipporag

    # Quick test on scenario 1 with ProGraph only
    python scripts/run_memhop_eval.py --scenario 1 --systems prograph
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prograph.data.memhop_loader import (
    get_session_turns,
    get_speaker_names,
    load_questions,
    load_scenario_bundle,
)
from prograph.judge import _strip_citations, llm_judge
from prograph.metrics import compute_all_metrics
from prograph.runners.base import make_embed_fn, make_llm_client

DATA_DIR = Path("data/memhop")
SCENARIOS_DIR = DATA_DIR / "scenarios"
CONVERSATIONS_DIR = DATA_DIR / "conversations"
QUESTIONS_DIR = DATA_DIR / "questions"
RESULTS_DIR = Path("results/memhop")

# Unified answer prompt — all systems use the same one to isolate retrieval quality
UNIFIED_PROMPT = """Answer the question based on the provided memories/information.
Give a short, specific answer (a name, date, number, or fact).
If you cannot answer, say "I don't know".

Information:
{context}

Question: {question}

Answer:"""


def create_runner(name, api_key, model, embed_fn, scenario, scenario_id=0):
    """Create a runner by name. Supports 7 paper-referenced systems + ProGraph ablations."""
    llm = make_llm_client(api_key, model)

    if name == "prograph":
        from prograph.runners.prograph_runner import ProGraphRunner
        speaker_names = get_speaker_names(scenario)
        known = [{"name": n, "type": "person"} for n in speaker_names]
        return ProGraphRunner(
            llm_client=llm, embed_fn=embed_fn,
            known_entities=known, top_k_profiles=5,
        )
    elif name == "mem0":
        from prograph.runners.mem0_runner import Mem0Runner
        speaker_names = get_speaker_names(scenario)
        # Mem0 supports 2 speakers natively. For multi-person scenarios, the first
        # two known speakers are mapped to speaker_a/speaker_b; remaining speakers
        # fall through to speaker_b's side (acceptable as a baseline).
        return Mem0Runner(
            llm_client=llm, api_key=api_key, llm_model=model,
            speaker_a=speaker_names[0] if len(speaker_names) > 0 else "PersonA",
            speaker_b=speaker_names[1] if len(speaker_names) > 1 else "PersonB",
            conv_id=100 + scenario_id,  # 100+ avoids collision with LoCoMo conv_id 0-9
        )
    elif name == "amem":
        from prograph.runners.amem_runner import AmemRunner
        return AmemRunner(llm_client=llm, api_key=api_key, llm_model=model)
    elif name == "rag":
        from prograph.runners.rag_runner import RAGRunner
        return RAGRunner(llm_client=llm, embed_fn=embed_fn)
    elif name == "fullcontext":
        from prograph.runners.fullcontext_runner import FullContextRunner
        return FullContextRunner(llm_client=llm)
    elif name == "hipporag":
        from prograph.runners.hipporag_runner import HippoRAGRunner
        return HippoRAGRunner(llm_client=llm, embed_fn=embed_fn)
    elif name == "oracle":
        from prograph.runners.oracle_runner import OracleRunner
        return OracleRunner(llm_client=llm)
    elif name.startswith("prograph_abl_"):
        # 2x2 factorial: prograph_abl_EX where bits = (Expansion, Residuals-in-context)
        mask = name[len("prograph_abl_"):]
        if len(mask) != 2 or any(c not in "01" for c in mask):
            raise ValueError(f"Invalid ablation mask: {name} (expected prograph_abl_EX with 2 bits)")
        from prograph.runners.prograph_runner import ProGraphRunner
        speaker_names = get_speaker_names(scenario)
        known = [{"name": n, "type": "person"} for n in speaker_names]
        return ProGraphRunner(
            llm_client=llm, embed_fn=embed_fn,
            known_entities=known, top_k_profiles=5,
            use_expansion=mask[0] == "1",
            use_residuals_in_context=mask[1] == "1",
        )
    else:
        raise ValueError(f"Unknown system: {name}")


def run_session_interleaved(runner, sessions, questions, llm_judge_client, system_name, embed_fn=None):
    """Session-interleaved evaluation: ingest session → answer newly answerable questions → repeat.

    This is the correct evaluation protocol for memory systems with graph/citation
    mechanisms that improve with use. Questions are only asked after ALL their
    evidence observations have appeared in ingested sessions.
    """
    session_turns = get_session_turns(sessions)
    total_sessions = len(session_turns)

    # Group questions by answerable_after_session
    answered_ids = set()
    results = []
    total_qs = len(questions)
    answered_count = 0

    for session_num in sorted(session_turns.keys()):
        turns = session_turns[session_num]
        print(f"  [{system_name}] Ingesting session {session_num}/{total_sessions} ({len(turns)} turns)...", flush=True)
        runner.ingest_session(turns)

        # Find questions that became answerable after this session
        newly_answerable = [
            q for q in questions
            if q.get("answerable_after_session", 0) == session_num
            and q["id"] not in answered_ids
        ]

        if newly_answerable:
            print(f"  [{system_name}] Answering {len(newly_answerable)} questions (after session {session_num}, memories={runner.get_memory_count()})...", flush=True)

            for qa in newly_answerable:
                answered_count += 1
                predicted = runner.answer_question(qa["question"], evidence=qa.get("evidence"))
                predicted_clean = _strip_citations(predicted)

                score = llm_judge(
                    qa["question"], qa["answer"], predicted,
                    llm_judge_client,
                )

                metrics = compute_all_metrics(predicted_clean, qa["answer"], embed_fn=embed_fn)

                results.append({
                    "qa_id": qa["id"],
                    "k": qa["k"],
                    "question": qa["question"],
                    "gold_answer": qa["answer"],
                    "predicted": predicted,
                    "judge_score": score,
                    "metrics": metrics,
                    "evidence_ids": [e["obs_id"] for e in qa.get("evidence", [])],
                    "answered_after_session": session_num,
                    "memory_count_at_answer": runner.get_memory_count(),
                })
                answered_ids.add(qa["id"])

    # Handle any questions not yet answered (answerable_after_session=0 or missing)
    remaining = [q for q in questions if q["id"] not in answered_ids]
    if remaining:
        print(f"  [{system_name}] Answering {len(remaining)} remaining questions...", flush=True)
        for qa in remaining:
            predicted = runner.answer_question(qa["question"], evidence=qa.get("evidence"))
            predicted_clean = _strip_citations(predicted)
            score = llm_judge(qa["question"], qa["answer"], predicted, llm_judge_client)
            metrics = compute_all_metrics(predicted_clean, qa["answer"], embed_fn=embed_fn)
            results.append({
                "qa_id": qa["id"], "k": qa["k"],
                "question": qa["question"], "gold_answer": qa["answer"],
                "predicted": predicted, "judge_score": score, "metrics": metrics,
                "evidence_ids": [e["obs_id"] for e in qa.get("evidence", [])],
                "answered_after_session": total_sessions,
                "memory_count_at_answer": runner.get_memory_count(),
            })

    print(f"  [{system_name}] Done. {len(results)}/{total_qs} questions answered.", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run MemHop benchmark evaluation")
    parser.add_argument("--scenario", default="1", help="Scenario ID (1-10) or 'all'")
    parser.add_argument("--systems", nargs="+", default=["prograph"],
                        choices=["prograph", "mem0", "amem", "rag", "fullcontext",
                                 "oracle", "hipporag",
                                 # 2x2 factorial (Expansion, Residuals-in-context)
                                 "prograph_abl_00", "prograph_abl_01",
                                 "prograph_abl_10", "prograph_abl_11"],
                        help="Systems to evaluate")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model")
    parser.add_argument("--output-dir", default=str(RESULTS_DIR), help="Output directory")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set")
        sys.exit(1)

    # Determine scenarios to run
    if args.scenario == "all":
        scenario_ids = list(range(1, 11))
    else:
        scenario_ids = [int(s) for s in args.scenario.split(",")]

    embed_fn = make_embed_fn()
    judge_llm = make_llm_client(api_key, args.model)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for scenario_id in scenario_ids:
        print(f"\n{'='*60}")
        print(f"Scenario {scenario_id}")
        print(f"{'='*60}")

        try:
            scenario, sessions, questions = load_scenario_bundle(
                SCENARIOS_DIR, CONVERSATIONS_DIR, QUESTIONS_DIR, scenario_id,
            )
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
            continue

        print(f"  People: {len(scenario['people'])}")
        print(f"  Sessions: {len(sessions)}")
        print(f"  Questions: {len(questions)}")

        for system_name in args.systems:
            print(f"\n  --- {system_name} ---")

            try:
                runner = create_runner(system_name, api_key, args.model, embed_fn, scenario, scenario_id)
                runner.reset()

                t0 = time.time()
                # Session-interleaved: ingest session → answer newly answerable Qs → repeat
                # This lets graph-based systems (CAM) build edges during evaluation
                results = run_session_interleaved(
                    runner, sessions, questions, judge_llm, system_name, embed_fn
                )
                total_time = time.time() - t0
                print(f"  Total time: {total_time:.0f}s", flush=True)

            except Exception as e:
                print(f"  ERROR: {system_name} failed: {e}", flush=True)
                import traceback
                traceback.print_exc()
                continue

            # Per-K accuracy
            k_values = sorted(set(q["k"] for q in questions))
            print(f"\n  Accuracy vs K:")
            for k in k_values:
                k_results = [r for r in results if r["k"] == k]
                if k_results:
                    acc = np.mean([r["judge_score"] for r in k_results])
                    print(f"    K={k}: {acc:.1%} ({len(k_results)} QAs)")

            overall_acc = np.mean([r["judge_score"] for r in results])
            print(f"    Overall: {overall_acc:.1%}")

            # Save per-system results
            out_path = output_dir / f"memhop_s{scenario_id:02d}_{system_name}.json"
            out_data = {
                "scenario_id": scenario_id,
                "system": system_name,
                "overall_accuracy": float(overall_acc),
                "per_k": {
                    k: {
                        "accuracy": float(np.mean([r["judge_score"] for r in results if r["k"] == k])),
                        "count": sum(1 for r in results if r["k"] == k),
                    }
                    for k in k_values
                },
                "qa_results": results,
            }
            with open(out_path, "w") as f:
                json.dump(out_data, f, indent=2, ensure_ascii=False)
            print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
