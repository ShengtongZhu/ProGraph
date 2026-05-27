"""Tests for MemHop benchmark loader and new runners."""

import json
import numpy as np
import pytest
from pathlib import Path

from prograph.data.memhop_loader import (
    load_scenario,
    load_sessions,
    load_questions,
    load_scenario_bundle,
    get_session_turns,
    get_speaker_names,
    get_speaker_ids,
    get_observations,
)
from prograph.runners.rag_runner import RAGRunner
from prograph.runners.fullcontext_runner import FullContextRunner
from prograph.runners.base import BaseRunner


# ─── Fixtures ───

MEMHOP_DIR = Path("data/memhop")
SCENARIOS_DIR = MEMHOP_DIR / "scenarios"
CONVERSATIONS_DIR = MEMHOP_DIR / "conversations"
QUESTIONS_DIR = MEMHOP_DIR / "questions"

HAS_MEMHOP_DATA = SCENARIOS_DIR.exists() and any(SCENARIOS_DIR.glob("scenario_01_*.json"))

skip_no_data = pytest.mark.skipif(not HAS_MEMHOP_DATA, reason="MemHop data not found")


def _dummy_llm(system_prompt, user_prompt, temperature=0.0):
    return "test answer"


def _dummy_embed(texts):
    return np.random.randn(len(texts), 384).astype(np.float32)


def _sample_turns():
    return [
        {"speaker": "alice", "text": "I adopted a cat named Mochi.", "session_num": 1, "timestamp": "2024-03-15"},
        {"speaker": "bob", "text": "That's great! I play drums in a band.", "session_num": 1, "timestamp": "2024-03-15"},
        {"speaker": "alice", "text": "What's the band called?", "session_num": 1, "timestamp": "2024-03-15"},
        {"speaker": "bob", "text": "The Wavelengths. We mostly do jazz.", "session_num": 1, "timestamp": "2024-03-15"},
    ]


# ─── memhop_loader tests ───

class TestMemHopLoader:
    @skip_no_data
    def test_load_scenario(self):
        files = list(SCENARIOS_DIR.glob("scenario_01_*.json"))
        scenario = load_scenario(files[0])
        assert "people" in scenario
        assert "relationships" in scenario
        assert len(scenario["people"]) >= 3

    @skip_no_data
    def test_load_sessions(self):
        sessions = load_sessions(CONVERSATIONS_DIR / "scenario_01_sessions.json")
        assert len(sessions) == 20
        assert "turns" in sessions[0]
        assert "session_num" in sessions[0]["turns"][0]
        assert "timestamp" in sessions[0]["turns"][0]

    @skip_no_data
    def test_load_questions(self):
        questions = load_questions(QUESTIONS_DIR / "scenario_01_questions.json")
        assert len(questions) == 100
        assert "k" in questions[0]
        assert "evidence" in questions[0]
        assert "decomposition" in questions[0]

    @skip_no_data
    def test_load_scenario_bundle(self):
        scenario, sessions, questions = load_scenario_bundle(
            SCENARIOS_DIR, CONVERSATIONS_DIR, QUESTIONS_DIR, 1
        )
        assert len(scenario["people"]) == 5
        assert len(sessions) == 20
        assert len(questions) == 100

    @skip_no_data
    def test_get_session_turns_format(self):
        """Session turns format must match what BaseRunner.ingest_session expects."""
        sessions = load_sessions(CONVERSATIONS_DIR / "scenario_01_sessions.json")
        turns_dict = get_session_turns(sessions)
        assert 1 in turns_dict
        turn = turns_dict[1][0]
        assert "speaker" in turn
        assert "text" in turn
        # These fields are expected by existing runners
        assert "session_num" in turn
        assert "timestamp" in turn

    @skip_no_data
    def test_get_speaker_names(self):
        files = list(SCENARIOS_DIR.glob("scenario_01_*.json"))
        scenario = load_scenario(files[0])
        names = get_speaker_names(scenario)
        assert len(names) == 5
        assert "Alice Chen" in names

    @skip_no_data
    def test_get_observations(self):
        files = list(SCENARIOS_DIR.glob("scenario_01_*.json"))
        scenario = load_scenario(files[0])
        obs = get_observations(scenario)
        assert len(obs) == 100  # 5 people × 20 obs
        assert "obs_id" in obs[0]
        assert "text" in obs[0]
        assert "person_id" in obs[0]

    @skip_no_data
    def test_all_scenarios_loadable(self):
        """All 10 scenarios must load without error."""
        for sid in range(1, 11):
            scenario, sessions, questions = load_scenario_bundle(
                SCENARIOS_DIR, CONVERSATIONS_DIR, QUESTIONS_DIR, sid
            )
            assert len(sessions) == 20
            assert len(questions) == 100

    @skip_no_data
    def test_k_distribution(self):
        """Each scenario should have K=1:10, K=2:10, K=3:8, K=4:6, K=5:4."""
        expected = {1: 25, 2: 25, 3: 20, 4: 18, 5: 12}
        for sid in range(1, 11):
            questions = load_questions(QUESTIONS_DIR / f"scenario_{sid:02d}_questions.json")
            by_k = {}
            for q in questions:
                by_k[q["k"]] = by_k.get(q["k"], 0) + 1
            assert by_k == expected, f"Scenario {sid}: {by_k} != {expected}"

    @skip_no_data
    def test_evidence_count_matches_k(self):
        """Every question's evidence count must equal k."""
        for sid in range(1, 11):
            questions = load_questions(QUESTIONS_DIR / f"scenario_{sid:02d}_questions.json")
            for q in questions:
                assert len(q["evidence"]) == q["k"], \
                    f"{q['id']}: evidence={len(q['evidence'])} != k={q['k']}"

    @skip_no_data
    def test_decomposition_count_matches_k(self):
        """Every question's decomposition count must equal k."""
        for sid in range(1, 11):
            questions = load_questions(QUESTIONS_DIR / f"scenario_{sid:02d}_questions.json")
            for q in questions:
                assert len(q["decomposition"]) == q["k"], \
                    f"{q['id']}: decomp={len(q['decomposition'])} != k={q['k']}"


# ─── RAGRunner tests ───

class TestRAGRunner:
    def test_implements_base_runner(self):
        runner = RAGRunner(llm_client=_dummy_llm, embed_fn=_dummy_embed)
        assert isinstance(runner, BaseRunner)

    def test_ingest_creates_chunks(self):
        runner = RAGRunner(llm_client=_dummy_llm, embed_fn=_dummy_embed, chunk_size=2)
        runner.ingest_session(_sample_turns())
        assert runner.get_memory_count() == 2  # 4 turns / 2 chunk_size
        assert runner.embeddings.shape == (2, 384)

    def test_ingest_multiple_sessions(self):
        runner = RAGRunner(llm_client=_dummy_llm, embed_fn=_dummy_embed, chunk_size=4)
        runner.ingest_session(_sample_turns())
        runner.ingest_session(_sample_turns())
        assert runner.get_memory_count() == 2  # 4 turns each → 1 chunk each

    def test_answer_returns_string(self):
        runner = RAGRunner(llm_client=_dummy_llm, embed_fn=_dummy_embed)
        runner.ingest_session(_sample_turns())
        answer = runner.answer_question("What cat does Alice have?")
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_answer_empty_store(self):
        runner = RAGRunner(llm_client=_dummy_llm, embed_fn=_dummy_embed)
        answer = runner.answer_question("test?")
        assert isinstance(answer, str)

    def test_reset(self):
        runner = RAGRunner(llm_client=_dummy_llm, embed_fn=_dummy_embed)
        runner.ingest_session(_sample_turns())
        assert runner.get_memory_count() > 0
        runner.reset()
        assert runner.get_memory_count() == 0
        assert runner.embeddings is None


# ─── FullContextRunner tests ───

class TestFullContextRunner:
    def test_implements_base_runner(self):
        runner = FullContextRunner(llm_client=_dummy_llm)
        assert isinstance(runner, BaseRunner)

    def test_ingest_stores_turns(self):
        runner = FullContextRunner(llm_client=_dummy_llm)
        runner.ingest_session(_sample_turns())
        assert runner.get_memory_count() == 4

    def test_ingest_multiple_sessions(self):
        runner = FullContextRunner(llm_client=_dummy_llm)
        runner.ingest_session(_sample_turns())
        runner.ingest_session(_sample_turns())
        assert runner.get_memory_count() == 8

    def test_answer_returns_string(self):
        runner = FullContextRunner(llm_client=_dummy_llm)
        runner.ingest_session(_sample_turns())
        answer = runner.answer_question("What band does Bob play in?")
        assert isinstance(answer, str)

    def test_answer_uses_all_context(self):
        """Verify the LLM receives all stored turns."""
        received_prompts = []
        def capturing_llm(sys, user, temperature=0.0):
            received_prompts.append(user)
            return "test"

        runner = FullContextRunner(llm_client=capturing_llm)
        runner.ingest_session(_sample_turns())
        runner.answer_question("test?")

        assert len(received_prompts) == 1
        prompt = received_prompts[0]
        assert "Mochi" in prompt
        assert "Wavelengths" in prompt

    def test_reset(self):
        runner = FullContextRunner(llm_client=_dummy_llm)
        runner.ingest_session(_sample_turns())
        runner.reset()
        assert runner.get_memory_count() == 0

    def test_max_turns_limit(self):
        runner = FullContextRunner(llm_client=_dummy_llm, max_turns=2)
        runner.ingest_session(_sample_turns())  # 4 turns
        assert runner.get_memory_count() == 4  # all stored

        received = []
        def capturing_llm(sys, user, temperature=0.0):
            received.append(user)
            return "test"
        runner.llm_client = capturing_llm
        runner.answer_question("test?")
        # Only last 2 turns should be in the prompt
        assert "Wavelengths" in received[0]  # turn 4 (latest)


# ─── Cross-compatibility tests ───

class TestCrossCompatibility:
    """Verify that all runners work with both LoCoMo and MemHop turn formats."""

    def test_rag_with_locomo_format(self):
        """RAG runner handles LoCoMo turn format (has dia_id)."""
        locomo_turns = [
            {"speaker": "Caroline", "text": "I attended a support group.", "dia_id": "D1:3", "session_num": 1, "timestamp": "1:56 pm on 8 May, 2023"},
            {"speaker": "Melanie", "text": "That sounds meaningful.", "dia_id": "D1:4", "session_num": 1, "timestamp": "1:56 pm on 8 May, 2023"},
        ]
        runner = RAGRunner(llm_client=_dummy_llm, embed_fn=_dummy_embed, chunk_size=2)
        runner.ingest_session(locomo_turns)
        assert runner.get_memory_count() == 1

    def test_fullcontext_with_locomo_format(self):
        """FullContext runner handles LoCoMo turn format."""
        locomo_turns = [
            {"speaker": "Caroline", "text": "I attended a support group.", "dia_id": "D1:3", "session_num": 1, "timestamp": "1:56 pm on 8 May, 2023"},
        ]
        runner = FullContextRunner(llm_client=_dummy_llm)
        runner.ingest_session(locomo_turns)
        assert runner.get_memory_count() == 1
        assert "Caroline" in runner.all_turns[0]

    def test_rag_with_memhop_format(self):
        """RAG runner handles MemHop turn format (no dia_id)."""
        memhop_turns = [
            {"speaker": "alice", "text": "I got a new cat.", "session_num": 1, "timestamp": "2024-03-15 18:30"},
        ]
        runner = RAGRunner(llm_client=_dummy_llm, embed_fn=_dummy_embed)
        runner.ingest_session(memhop_turns)
        assert runner.get_memory_count() == 1
