#!/usr/bin/env python3
"""Run CAM experiments on LoCoMo.

Architecture:
    Three independent systems (Mem0, A-Mem, CAM), each with its own
    extraction + storage + retrieval. Evaluated by a shared EvalOrchestrator.

Usage:
    # Main experiment: all three systems
    python scripts/run_experiment.py --conv 0 --systems mem0 amem cam

    # CAM ablation only
    python scripts/run_experiment.py --conv 0 --systems cam --ablation

    # Quick verification (first 3 sessions)
    python scripts/run_experiment.py --conv 0 --systems cam --max-sessions 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prograph.data.locomo_loader import load_speaker_names
from prograph.eval_orchestrator import EvalOrchestrator
from prograph.runners.base import make_embed_fn, make_llm_client


# LoCoMo is a third-party dataset (Maharana et al., 2024). Download from
# https://github.com/snap-research/locomo and place files in the expected path.
DATA_PATH = "dataset/locomo10.json"


def create_runners(api_key: str, model: str, embed_fn, conv_id: int, only: set = None) -> dict:
    """Create system runners. If `only` is given, create only those (avoids
    expensive/conflicting inits like Mem0's Qdrant when running ProGraph alone)."""
    llm = make_llm_client(api_key, model)

    runners = {}
    want = (lambda name: only is None or name in only)

    if want("mem0"):
        speaker_a, speaker_b = load_speaker_names(DATA_PATH, conv_id)
        from prograph.runners.mem0_runner import Mem0Runner
        runners["mem0"] = Mem0Runner(
            llm_client=llm, api_key=api_key,
            llm_model=model, embed_model="all-MiniLM-L6-v2",
            speaker_a=speaker_a, speaker_b=speaker_b,
            conv_id=conv_id,
        )

    if want("amem"):
        from prograph.runners.amem_runner import AmemRunner
        runners["amem"] = AmemRunner(
            llm_client=llm, api_key=api_key,
            llm_model=model, embed_model="all-MiniLM-L6-v2",
        )

    if want("hipporag"):
        from prograph.runners.hipporag_runner import HippoRAGRunner
        runners["hipporag"] = HippoRAGRunner(
            llm_client=llm, embed_fn=embed_fn,
        )

    if want("rag"):
        from prograph.runners.rag_runner import RAGRunner
        runners["rag"] = RAGRunner(
            llm_client=llm, embed_fn=embed_fn,
        )

    if want("fullcontext"):
        from prograph.runners.fullcontext_runner import FullContextRunner
        runners["fullcontext"] = FullContextRunner(
            llm_client=llm,
        )

    # ProGraph + 2x2 ablation factorial (Expansion, Residuals-in-context)
    need_prograph = want("prograph") or any(
        only and n.startswith("prograph_abl_") for n in (only or [])
    )
    if need_prograph:
        from prograph.runners.prograph_runner import ProGraphRunner

        if want("prograph"):
            runners["prograph"] = ProGraphRunner(
                llm_client=llm, embed_fn=embed_fn,
            )

        for e in (0, 1):
            for d in (0, 1):
                mask = f"{e}{d}"
                key = f"prograph_abl_{mask}"
                if want(key):
                    runners[key] = ProGraphRunner(
                        llm_client=llm, embed_fn=embed_fn,
                        use_expansion=bool(e),
                        use_residuals_in_context=bool(d),
                    )

    return runners


def main():
    parser = argparse.ArgumentParser(description="Run ProGraph experiments on LoCoMo")
    parser.add_argument("--conv", type=int, default=0, help="Conversation ID (0-9)")
    parser.add_argument("--max-sessions", type=int, default=None, help="Limit sessions (for verification)")
    parser.add_argument("--systems", nargs="+", default=["prograph"],
                        choices=["prograph", "mem0", "amem", "rag", "fullcontext",
                                 "hipporag",
                                 "prograph_abl_00", "prograph_abl_01",
                                 "prograph_abl_10", "prograph_abl_11"],
                        help="Systems to run")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--output-dir", default="results", help="Output directory")
    args = parser.parse_args()

    # Load environment
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not found. Set it in .env or environment.")
        sys.exit(1)

    if not Path(DATA_PATH).exists():
        print(f"ERROR: LoCoMo data file not found: {DATA_PATH}")
        print("LoCoMo is a third-party dataset (Maharana et al., 2024).")
        print("Download from https://github.com/snap-research/locomo and place")
        print(f"`locomo10.json` at: {DATA_PATH}")
        sys.exit(1)

    # Initialize shared embedding model
    embed_fn = make_embed_fn()

    # Create orchestrator
    llm_for_judge = make_llm_client(api_key, args.model)
    orchestrator = EvalOrchestrator(llm_client=llm_for_judge, embed_fn=embed_fn)

    # Select runners
    all_runners = create_runners(api_key, args.model, embed_fn, args.conv, only=set(args.systems))

    if not all_runners:
        print("ERROR: No runners selected. See --help for available systems.")
        sys.exit(1)

    # Run experiments
    all_results = {}
    for name, runner in all_runners.items():
        print(f"\n{'='*60}")
        print(f"Running: {name}")
        print(f"{'='*60}")

        runner.reset()
        start_time = time.time()

        result = orchestrator.evaluate(
            runner, DATA_PATH,
            conv_id=args.conv,
            system_name=name,
            max_sessions=args.max_sessions,
        )

        elapsed = time.time() - start_time
        all_results[name] = result

        print(f"  Accuracy: {result.final_accuracy:.4f}")
        print(f"  Memories: {runner.get_memory_count()}")
        print(f"  Time: {elapsed:.1f}s")
        if result.final_metrics:
            for k, v in result.final_metrics.items():
                print(f"  {k}: {v:.4f}")

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, result in all_results.items():
        output_path = output_dir / f"{name}_conv{args.conv}.json"
        orchestrator.save_result(result, output_path)
        print(f"\nSaved: {output_path}")

    # Print comparison table
    if len(all_results) > 1:
        print(f"\n{'System':<20} {'Accuracy':>10} {'F1':>8} {'BLEU-1':>8} {'ROUGE-L':>8} {'QAs':>6}")
        print("-" * 65)
        for name, result in all_results.items():
            m = result.final_metrics
            print(f"{name:<20} {result.final_accuracy:>10.4f} "
                  f"{m.get('f1', 0):>8.4f} {m.get('bleu1', 0):>8.4f} "
                  f"{m.get('rouge_l', 0):>8.4f} {len(result.qa_results):>6}")


if __name__ == "__main__":
    main()
