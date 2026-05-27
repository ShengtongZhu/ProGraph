"""Load and parse LoCoMo dataset into flat memory lists and raw conversations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


def load_locomo_observations(
    json_path: str | Path,
    conv_id: int,
) -> List[Dict[str, Any]]:
    """Load observations from a single LoCoMo conversation.

    Flattens the nested observation structure into a list of memory dicts.

    Args:
        json_path: Path to locomo10.json.
        conv_id: Conversation index (0-9).

    Returns:
        List of dicts with keys: mem_id, text, dia_id, session_id, speaker, conv_id.
    """
    with open(json_path) as f:
        data = json.load(f)
    conv = data[conv_id]
    return _parse_observations(conv["observation"], conv_id)


def load_all_conversations(
    json_path: str | Path,
) -> Dict[int, List[Dict[str, Any]]]:
    """Load observations from all LoCoMo conversations.

    Returns:
        Dict mapping conv_id (int) to its memory list.
    """
    with open(json_path) as f:
        data = json.load(f)
    result = {}
    for conv_id, conv in enumerate(data):
        result[conv_id] = _parse_observations(conv["observation"], conv_id)
    return result


def _parse_observations(
    observation: Dict[str, Any], conv_id: int
) -> List[Dict[str, Any]]:
    """Parse nested observation dict into flat memory list."""
    memories: List[Dict[str, Any]] = []
    idx = 0
    for session_key in sorted(observation.keys()):
        session_data = observation[session_key]
        # Extract session number from key like "session_1_observation"
        session_id = session_key.replace("_observation", "")
        for speaker, obs_list in session_data.items():
            for text, dia_id in obs_list:
                memories.append(
                    {
                        "mem_id": f"conv{conv_id}_obs_{idx:03d}",
                        "text": text,
                        "dia_id": dia_id,
                        "session_id": session_id,
                        "speaker": speaker,
                        "conv_id": conv_id,
                    }
                )
                idx += 1
    return memories


def load_raw_conversations(
    json_path: str | Path,
    conv_id: int,
) -> Dict[int, List[Dict[str, Any]]]:
    """Load raw conversation turns grouped by session number.

    Returns:
        Dict mapping session number (int, 1-based) to list of turn dicts.
        Each turn: {speaker, text, dia_id, session_num, timestamp}.
    """
    with open(json_path) as f:
        data = json.load(f)
    conv = data[conv_id]
    conversation = conv["conversation"]

    sessions: Dict[int, List[Dict[str, Any]]] = {}
    session_keys = [
        k for k in conversation.keys()
        if k.startswith("session_") and not k.endswith("_date_time")
    ]

    for sk in sorted(session_keys, key=_session_sort_key):
        num = _session_sort_key(sk)
        turns = conversation[sk]
        timestamp = conversation.get(f"{sk}_date_time", "")

        session_turns = []
        for turn in turns:
            session_turns.append({
                "speaker": turn["speaker"],
                "text": turn["text"],
                "dia_id": turn.get("dia_id", ""),
                "session_num": num,
                "timestamp": timestamp,
            })
        sessions[num] = session_turns

    return sessions


def load_qa_with_session_mapping(
    json_path: str | Path,
    conv_id: int,
) -> List[Dict[str, Any]]:
    """Load QA list with each QA's earliest answerable session number.

    Each QA gets an extra field `answerable_after_session` = max D number
    in its evidence. QA with no evidence gets session 0.

    Returns:
        List of QA dicts with added `answerable_after_session` field.
    """
    with open(json_path) as f:
        data = json.load(f)
    qa_list = data[conv_id]["qa"]

    result = []
    for qi, q in enumerate(qa_list):
        evidence = q.get("evidence", [])
        max_session = 0
        for e in evidence:
            match = re.match(r"D(\d+):", e)
            if match:
                max_session = max(max_session, int(match.group(1)))

        category = q.get("category", 0)
        # Category 5 = adversarial (unanswerable, contains false premises).
        # Gold answer is "unanswerable"; adversarial_answer is the WRONG answer
        # a naive system would give. Matching adversarial_answer = failure.
        if category == 5:
            answer = "unanswerable"
            adversarial_answer = q.get("adversarial_answer", "")
        else:
            answer = q.get("answer", "")
            adversarial_answer = ""

        qa_entry = {
            "qa_id": qi,
            "question": q["question"],
            "answer": answer,
            "adversarial_answer": adversarial_answer,
            "evidence": evidence,
            "category": category,
            "answerable_after_session": max_session,
        }
        result.append(qa_entry)

    return result


def load_speaker_names(
    json_path: str | Path,
    conv_id: int,
) -> tuple[str, str]:
    """Load the two speaker names from a LoCoMo conversation.

    Returns:
        (speaker_a_name, speaker_b_name) e.g. ("Caroline", "Melanie").
    """
    with open(json_path) as f:
        data = json.load(f)
    conv = data[conv_id]["conversation"]
    return conv["speaker_a"], conv["speaker_b"]


def get_answerable_qas(
    qa_list: List[Dict[str, Any]],
    current_session: int,
    answered_ids: Set[int],
) -> List[Dict[str, Any]]:
    """Return QAs answerable after the current session that haven't been answered."""
    return [
        q for q in qa_list
        if q["answerable_after_session"] <= current_session
        and q["qa_id"] not in answered_ids
    ]


def _session_sort_key(session_key: str) -> int:
    """Extract session number for sorting: 'session_1' -> 1."""
    match = re.search(r"session_(\d+)", session_key)
    return int(match.group(1)) if match else 0
