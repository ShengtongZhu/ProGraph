"""Unified evaluation orchestrator for system-level comparison.

Runs any BaseRunner through session-interleaved LoCoMo evaluation
with shared metrics (LLM-as-Judge + traditional NLP metrics).
"""

# ============================================================================
# EvalOrchestrator —— unified evaluation orchestrator
# ============================================================================
# Why we need the session-interleaved protocol (instead of ingesting all
# sessions first and then answering all questions):
#   Each question in the LoCoMo dataset is annotated with "answerable_after_session",
#   i.e. the question only becomes answerable after ingesting the N-th session.
#   The session-interleaved protocol simulates the real scenario: the user
#   chats and asks follow-up questions, and the system must answer while
#   memories continually accumulate. This is also the core protocol of paper §5.
#
# Data-structure design:
#   - QAResult: captures all information for a single QA (prediction, judge score, traditional metrics)
#   - SessionResult: snapshot at the end of each session (session accuracy, cumulative accuracy, memory count)
#     session_accuracy is used to analyze how the memory system's performance changes as the conversation progresses
#   - ExperimentResult: all data for one complete experiment, serializable for saving
# ============================================================================

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from prograph.data.locomo_loader import load_qa_with_session_mapping, load_raw_conversations
from prograph.judge import _parse_judge_response, _strip_citations, JUDGE_PROMPT, ADVERSARIAL_JUDGE_PROMPT
from prograph.metrics import compute_all_metrics
from prograph.runners.base import BaseRunner


@dataclass
class QAResult:
    """Result for a single QA evaluation."""

    qa_id: int
    session_num: int            # Index of the session after which this question was answered
    question: str
    gold_answer: str
    predicted: str
    judge_score: float          # LLM-as-Judge score: 1.0 (correct) or 0.0 (incorrect)
    category: int = 0           # LoCoMo question category (1-5), used for per-category analysis
    metrics: Dict[str, float] = field(default_factory=dict)  # F1/BLEU/BERTScore and other traditional metrics


@dataclass
class SessionResult:
    """Aggregated metrics for one session."""

    session_num: int
    qas_answered: int           # Number of newly-answered questions in this session
    cumulative_qas: int         # Total number of questions answered through this session
    accuracy: float             # Cumulative judge accuracy (average over all answered questions)
    session_accuracy: float     # Judge accuracy over only the newly-answered questions in this session
    memory_count: int           # Current number of memories in the memory store


@dataclass
class ExperimentResult:
    """Full result of one experiment run."""

    system_name: str
    conv_id: int
    sessions: List[SessionResult]
    qa_results: List[QAResult]
    final_accuracy: float       # Final judge accuracy
    final_metrics: Dict[str, float]  # Final traditional metrics (averaged over all questions)


class EvalOrchestrator:
    """Orchestrates session-interleaved evaluation for any BaseRunner.

    Usage:
        orchestrator = EvalOrchestrator(llm_client, embed_fn)
        result = orchestrator.evaluate(runner, "data/locomo10.json", conv_id=0)
    """

    def __init__(
        self,
        llm_client: Callable[[str, str], str],
        embed_fn: Optional[Callable] = None,
    ) -> None:
        self.llm_client = llm_client
        self.embed_fn = embed_fn

    def evaluate(
        self,
        runner: BaseRunner,
        json_path: str | Path,
        conv_id: int,
        system_name: str = "unknown",
        max_sessions: int | None = None,
    ) -> ExperimentResult:
        """Run session-interleaved evaluation on one conversation.

        For each session:
        1. Ingest session turns into the runner
        2. Answer all newly-answerable QAs
        3. Score answers with shared metrics
        """
        sessions = load_raw_conversations(json_path, conv_id)
        qa_list = load_qa_with_session_mapping(json_path, conv_id)
        answered_ids: set = set()

        all_qa_results: List[QAResult] = []
        all_scores: List[float] = []
        session_results: List[SessionResult] = []

        session_keys = sorted(sessions.keys())
        if max_sessions is not None:
            session_keys = session_keys[:max_sessions]
        total_sessions = len(session_keys)
        for session_num in session_keys:
            turns = sessions[session_num]

            # (1) Ingest the conversation turns of the current session
            print(f"  [{system_name}] Session {session_num}/{total_sessions} — ingesting {len(turns)} turns...", flush=True)
            runner.ingest_session(turns)
            print(f"  [{system_name}] Session {session_num}/{total_sessions} — ingestion done, memories: {runner.get_memory_count()}", flush=True)

            # (2) Find QAs that became answerable after the current session and have not yet been answered
            answerable = [
                q for q in qa_list
                if q["answerable_after_session"] <= session_num
                and q["qa_id"] not in answered_ids
            ]

            session_scores: List[float] = []
            total_qa = len(answerable)
            print(f"  [{system_name}] Session {session_num}/{total_sessions} — answering {total_qa} QAs...", flush=True)

            for qa_idx, qa in enumerate(answerable, 1):
                # (3) Get the answer (pass in category so the runner can pick a category-specific prompt)
                if qa_idx % 5 == 1 or qa_idx == total_qa:
                    print(f"    QA {qa_idx}/{total_qa} (cat{qa.get('category', 0)})", flush=True)
                predicted = runner.answer_question(
                    qa["question"],
                    category=qa.get("category", 0),
                    adversarial_answer=qa.get("adversarial_answer", ""),
                )

                # (4) LLM-as-Judge scoring
                judge_score = self._judge(
                    qa["question"], qa["answer"], predicted,
                    category=qa.get("category", 0),
                    adversarial_answer=qa.get("adversarial_answer", ""),
                )

                # (5) Compute traditional NLP metrics (F1/BLEU/BERTScore)
                # Strip citation markers ([mem_XXXX]) first to avoid citation format interfering with metric computation
                predicted_clean = _strip_citations(predicted)
                trad_metrics = compute_all_metrics(
                    predicted_clean, str(qa["answer"]),
                    embed_fn=self.embed_fn,
                )

                qa_result = QAResult(
                    qa_id=qa["qa_id"],
                    session_num=session_num,
                    question=qa["question"],
                    gold_answer=qa["answer"],
                    predicted=predicted,
                    judge_score=judge_score,
                    category=qa.get("category", 0),
                    metrics=trad_metrics,
                )
                all_qa_results.append(qa_result)
                session_scores.append(judge_score)
                all_scores.append(judge_score)
                answered_ids.add(qa["qa_id"])

            # (6) Collect session metrics
            sess_acc = float(np.mean(session_scores)) if session_scores else 0.0
            cum_acc = float(np.mean(all_scores)) if all_scores else 0.0
            print(f"  [{system_name}] Session {session_num} done — "
                  f"session_acc={sess_acc:.3f}, cumulative_acc={cum_acc:.3f}, "
                  f"memories={runner.get_memory_count()}", flush=True)

            session_results.append(SessionResult(
                session_num=session_num,
                qas_answered=len(session_scores),
                cumulative_qas=len(answered_ids),
                accuracy=cum_acc,
                session_accuracy=sess_acc,
                memory_count=runner.get_memory_count(),
            ))

        # Aggregate traditional metrics across all QAs
        final_metrics = {}
        if all_qa_results:
            metric_keys = all_qa_results[0].metrics.keys()
            for key in metric_keys:
                values = [r.metrics[key] for r in all_qa_results if key in r.metrics]
                if values:
                    final_metrics[key] = float(np.mean(values))

        return ExperimentResult(
            system_name=system_name,
            conv_id=conv_id,
            sessions=session_results,
            qa_results=all_qa_results,
            final_accuracy=float(np.mean(all_scores)) if all_scores else 0.0,
            final_metrics=final_metrics,
        )

    def _judge(
        self,
        question: str,
        gold_answer: str,
        predicted: str,
        category: int = 0,
        adversarial_answer: str = "",
    ) -> float:
        """LLM-as-Judge evaluation."""
        # Strip citation markers first so [mem_XXXX] does not interfere with judge decisions
        predicted_clean = _strip_citations(predicted)

        # cat5 (adversarial questions) uses a dedicated prompt: judge whether the system correctly refuses to answer
        # Other categories use the standard prompt: judge whether the answer is semantically consistent with gold_answer
        if category == 5:
            user_prompt = ADVERSARIAL_JUDGE_PROMPT.format(
                question=question,
                predicted=predicted_clean,
                adversarial_answer=adversarial_answer,
            )
        else:
            user_prompt = JUDGE_PROMPT.format(
                question=question,
                gold_answer=gold_answer,
                predicted=predicted_clean,
            )

        response = self.llm_client(
            "You are a precise answer evaluator. Output only 'correct' or 'incorrect'.",
            user_prompt,
        )
        return _parse_judge_response(response)

    @staticmethod
    def save_result(result: ExperimentResult, path: str | Path) -> None:
        """Save experiment result to JSON."""
        data = {
            "system_name": result.system_name,
            "conv_id": result.conv_id,
            "final_accuracy": result.final_accuracy,
            "final_metrics": result.final_metrics,
            "sessions": [asdict(s) for s in result.sessions],
            "qa_results": [asdict(q) for q in result.qa_results],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
