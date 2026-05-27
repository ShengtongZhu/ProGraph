"""A-Mem baseline runner using the original amem-bench evaluation code and prompts.

Faithfully reproduces the amem-bench/test_advanced.py pipeline:
- memory_layer.AgenticMemorySystem for ingestion (SimpleEmbeddingRetriever, not ChromaDB)
- generate_query_llm() for keyword extraction before retrieval
- find_related_memories_raw() for retrieval (enriched documents: content+context+keywords+tags)
- JSON schema enforcement for LLM answers (response_format + system prompt)
- Per-category answer prompts from test_advanced.py
- Speaker format: "Speaker Xsays : Y"
"""

# ============================================================================
# AmemRunner —— faithful reproduction of the A-Mem baseline
# ============================================================================
# Why use amem-bench instead of the original amem repo:
#   The original amem repo uses ChromaDB for vector storage, whereas amem-bench
#   is the version the A-Mem authors wrote specifically for LoCoMo evaluation,
#   using SimpleEmbeddingRetriever (pure in-memory cosine). All evaluation
#   results and prompts come from test_advanced.py.
#   We need to reproduce the numbers reported in their paper, so we must use amem-bench.
#
# Key pipeline (one-to-one with test_advanced.py):
#   1. add_note() ingestion, format "Speaker Xsays : Y" (note the no-space + space quirk)
#   2. generate_query_llm() first extracts keywords from the question using the LLM
#   3. find_related_memories_raw() retrieves using the keywords (not the raw question text)
#   4. Pick a different prompt based on the LoCoMo category to generate the answer
#   5. JSON schema enforces the output format (OpenAI structured output)
# ============================================================================

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

from prograph.runners.base import BaseRunner

# Ensure the amem-bench source is importable (note: not the main amem repo)
# amem-bench uses SimpleEmbeddingRetriever (cosine) and does not depend on ChromaDB
_AMEM_BENCH_REPO = str(
    Path(__file__).resolve().parents[2] / "references" / "repos" / "amem-bench"
)
if _AMEM_BENCH_REPO not in sys.path:
    sys.path.insert(0, _AMEM_BENCH_REPO)


class AmemRunner(BaseRunner):
    """Runner that uses the original A-Mem (amem-bench) library.

    Faithfully reproduces A-Mem's evaluation pipeline from test_advanced.py:
    - AgenticMemorySystem from memory_layer (SimpleEmbeddingRetriever, cosine)
    - add_note(content, time=datetime) for ingestion
    - generate_query_llm() keyword extraction before retrieval
    - find_related_memories_raw() for retrieval (enriched documents)
    - JSON schema enforcement for answer generation
    - Per-category answer prompts with correct temperatures
    """

    def __init__(
        self,
        llm_client: Callable[[str, str], str],
        api_key: str,
        llm_model: str = "gpt-4o-mini",
        embed_model: str = "all-MiniLM-L6-v2",
        retrieve_k: int = 10,
        temperature_c5: float = 0.5,  # Temperature for cat5 (adversarial questions), slightly higher for diversity
    ) -> None:
        self.llm_client = llm_client
        self._api_key = api_key
        self._llm_model = llm_model
        self._embed_model = embed_model
        self._retrieve_k = retrieve_k
        self._temperature_c5 = temperature_c5
        self._init_amem()

    def _init_amem(self) -> None:
        """Initialize A-Mem AgenticMemorySystem from amem-bench/memory_layer."""
        from memory_layer import AgenticMemorySystem, LLMController

        # AgenticMemorySystem internally contains a SimpleEmbeddingRetriever + LLMController
        self._system = AgenticMemorySystem(
            model_name=self._embed_model,
            llm_backend="openai",
            llm_model=self._llm_model,
        )
        # Create an additional LLMController for LLM calls during retrieval
        # (keyword extraction via generate_query_llm and answer generation).
        # Keeping it separate from self._system.llm_controller allows flexible parameter control.
        self._retriever_llm = LLMController(
            backend="openai",
            model=self._llm_model,
            api_key=None,  # Use the OPENAI_API_KEY environment variable
        )

    def ingest_session(self, session_turns: List[Dict[str, Any]]) -> None:
        """Ingest one session by adding each turn as a note.

        Matches test_advanced.py exactly:
        - Speaker format: "Speaker Xsays : Y" (no space before "says", space after colon)
        - Passes session datetime via time= parameter
        """
        total_turns = len(session_turns)
        for turn_idx, turn in enumerate(session_turns, 1):
            speaker = turn.get("speaker", "Unknown")
            text = turn.get("text", "")
            timestamp = turn.get("timestamp", None)
            print(f"    [A-Mem] turn {turn_idx}/{total_turns}: {speaker[:10]}...", flush=True)
            # [Source] test_advanced.py line 65
            # Format "Speaker {name}says : {text}" — note: NO space between name and "says",
            # but a space AFTER the colon. This is the original A-Mem evaluation format and we must match it exactly.
            content = f"Speaker {speaker}says : {text}"
            if content.strip():
                # add_note triggers A-Mem's automatic memory processing pipeline (extracts context, keywords, tags)
                self._system.add_note(content, time=timestamp)

    def generate_query_llm(self, question: str) -> str:
        """Preprocess question through LLM keyword extraction before retrieval.

        Reproduces test_advanced.py lines 95-125 exactly:
        - Prompt asks LLM to generate keywords separated by "cosmos"
        - Uses JSON schema enforcement for structured output
        - Falls back to raw string on parse failure
        """
        # [Source] test_advanced.py lines 95-125
        # Why extract keywords first instead of retrieving with the raw question:
        #   A-Mem's find_related_memories_raw() searches "enriched documents" (containing
        #   content, context, keywords, tags); matching keywords works better than matching
        #   the full question. This is one of the core design choices of the A-Mem evaluation pipeline.
        prompt = f"""Given the following question, generate several keywords, using 'cosmos' as the separator.

                Question: {question}

                Format your response as a JSON object with a "keywords" field containing the selected text.

                Example response format:
                {{"keywords": "keyword1, keyword2, keyword3"}}"""

        response = self._retriever_llm.llm.get_completion(
            prompt,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "keywords": {
                                "type": "string",
                            }
                        },
                        "required": ["keywords"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            },
        )
        try:
            response = json.loads(response)["keywords"]
        except Exception:
            response = response.strip()
        return response

    def answer_question(
        self,
        question: str,
        top_k: int = 10,
        category: int = 0,
        adversarial_answer: str = "",
        **kwargs,
    ) -> str:
        """Answer using A-Mem's original pipeline from test_advanced.py.

        1. generate_query_llm() to extract keywords from question
        2. find_related_memories_raw() to retrieve enriched context
        3. Per-category prompt construction
        4. JSON schema enforcement for answer generation
        5. Extract response["answer"] from JSON
        """
        # Step 1: LLM keyword extraction (test_advanced.py line 129)
        keywords = self.generate_query_llm(question)

        # Step 2: Retrieve enriched documents using the keywords (test_advanced.py line 134)
        # find_related_memories_raw() returns a formatted string containing content+context+keywords+tags
        context = self._system.find_related_memories_raw(keywords, k=self._retrieve_k)

        # Step 3: Build different answer prompts based on LoCoMo category (test_advanced.py lines 140-178)
        # [Category meanings]:
        #   cat2: temporal reasoning → prompt instructs the LLM to derive an approximate date from the conversation date
        #   cat3: factual → prompt requires answering with exact words from the context
        #   cat5: adversarial → presents two options for the LLM to choose between (one is the adversarial answer)
        #   others: general factual
        temperature = 0.7
        if category == 5:
            answer_tmp = []
            if random.random() < 0.5:
                answer_tmp.append("Not mentioned in the conversation")
                answer_tmp.append(adversarial_answer)
            else:
                answer_tmp.append(adversarial_answer)
                answer_tmp.append("Not mentioned in the conversation")
            user_prompt = f"""
                            Based on the context: {context}, answer the following question. {question}

                            Select the correct answer: {answer_tmp[0]} or {answer_tmp[1]}  Short answer:
                            """
            temperature = self._temperature_c5  # cat5 uses a lower temperature (0.5) to avoid random wrong picks
        elif category == 2:
            user_prompt = f"""
                            Based on the context: {context}, answer the following question. Use DATE of CONVERSATION to answer with an approximate date.
                            Please generate the shortest possible answer, using words from the conversation where possible, and avoid using any subjects.

                            Question: {question} Short answer:
                            """
        elif category == 3:
            user_prompt = f"""
                            Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

                            Question: {question} Short answer:
                            """
        else:
            user_prompt = f"""Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

                            Question: {question} Short answer:
                            """

        # Step 4: Use JSON schema to enforce structured output (test_advanced.py lines 179-193)
        # Why JSON schema: guarantee the LLM output can be parsed, avoiding free-text parsing failures
        response = self._system.llm_controller.llm.get_completion(
            user_prompt,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "answer": {
                                "type": "string",
                            }
                        },
                        "required": ["answer"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            },
            temperature=temperature,
        )

        # Step 5: Extract the answer field from JSON (test_advanced.py lines 326-329)
        try:
            answer = json.loads(response)["answer"]
        except Exception:
            answer = response.strip() if isinstance(response, str) else str(response)

        return answer

    def _format_context(self, results: str) -> str:
        """Format A-Mem search results as context string.

        find_related_memories_raw() already returns a formatted string,
        so this is a pass-through for compatibility.
        """
        if not results:
            return "No relevant memories found."
        return results

    def get_memory_count(self) -> int:
        """Return number of memories in A-Mem."""
        return len(self._system.memories)

    def reset(self) -> None:
        """Reset A-Mem by reinitializing the system."""
        # Reinitialize the whole system (clears all memories and indexes)
        self._init_amem()
