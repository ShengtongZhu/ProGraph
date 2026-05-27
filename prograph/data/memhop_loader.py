"""Load and parse MemHop benchmark data for memory system evaluation.

Converts MemHop's multi-person scenario format into BaseRunner-compatible
session turns, matching the interface that locomo_loader provides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_scenario(scenario_path: str | Path) -> Dict[str, Any]:
    """Load a MemHop scenario definition (people, observations, relationships)."""
    with open(scenario_path) as f:
        return json.load(f)


def load_sessions(
    sessions_path: str | Path,
    name_map: Dict[str, str] | None = None,
) -> List[Dict[str, Any]]:
    """Load MemHop conversation sessions.

    Args:
        sessions_path: Path to scenario_XX_sessions.json.
        name_map: Optional mapping from person_id to full name.
            If provided, turns' speaker field is converted to full names
            for compatibility with runners that match on speaker names
            (e.g., Mem0Runner).

    Returns list of session dicts, each containing turns in BaseRunner format:
        {speaker, text, session_num, timestamp}
    """
    with open(sessions_path) as f:
        data = json.load(f)

    sessions_raw = data.get("sessions", data) if isinstance(data, dict) else data
    sessions = []
    for i, s in enumerate(sessions_raw):
        session_num = i + 1
        date = s.get("date", "")
        turns = []
        for turn in s.get("turns", []):
            speaker_id = turn["speaker"]
            speaker_name = name_map.get(speaker_id, speaker_id) if name_map else speaker_id
            turns.append({
                "speaker": speaker_name,
                "text": turn["text"],
                "session_num": session_num,
                "timestamp": date,
            })
        sessions.append({
            "session_id": s.get("session_id", f"session_{session_num:02d}"),
            "session_num": session_num,
            "date": date,
            "participants": s.get("participants", []),
            "turns": turns,
        })
    return sessions


def load_questions(questions_path: str | Path) -> List[Dict[str, Any]]:
    """Load MemHop K-hop questions.

    Returns list of question dicts with: id, question, answer, k, evidence, decomposition.
    """
    with open(questions_path) as f:
        data = json.load(f)
    return data.get("questions", data) if isinstance(data, dict) else data


def load_scenario_bundle(
    scenario_dir: str | Path,
    conversations_dir: str | Path,
    questions_dir: str | Path,
    scenario_id: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load all data for one scenario.

    Args:
        scenario_dir: Directory containing scenario_XX_*.json files.
        conversations_dir: Directory containing scenario_XX_sessions.json files.
        questions_dir: Directory containing scenario_XX_questions.json files.
        scenario_id: Scenario number (1-10).

    Returns:
        (scenario_dict, sessions_list, questions_list)
    """
    scenario_dir = Path(scenario_dir)
    conversations_dir = Path(conversations_dir)
    questions_dir = Path(questions_dir)

    # Find scenario file (name varies)
    scen_files = list(scenario_dir.glob(f"scenario_{scenario_id:02d}_*.json"))
    if not scen_files:
        raise FileNotFoundError(f"No scenario file for scenario {scenario_id}")

    scenario = load_scenario(scen_files[0])
    # Build person_id → full name mapping for speaker resolution
    name_map = {p["person_id"]: p["name"] for p in scenario["people"]}
    sessions = load_sessions(
        conversations_dir / f"scenario_{scenario_id:02d}_sessions.json",
        name_map=name_map,
    )
    questions = load_questions(questions_dir / f"scenario_{scenario_id:02d}_questions.json")

    return scenario, sessions, questions


def get_session_turns(sessions: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """Convert sessions list to {session_num: [turns]} dict.

    This matches the return format of locomo_loader.load_raw_conversations(),
    making it compatible with existing runners' ingest_session().
    """
    return {s["session_num"]: s["turns"] for s in sessions}


def get_speaker_names(scenario: Dict[str, Any]) -> List[str]:
    """Get all speaker names from a scenario."""
    return [p["name"] for p in scenario["people"]]


def get_speaker_ids(scenario: Dict[str, Any]) -> List[str]:
    """Get all speaker person_ids from a scenario."""
    return [p["person_id"] for p in scenario["people"]]


def get_observations(scenario: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Get all observations from a scenario as a flat list."""
    obs = []
    for p in scenario["people"]:
        for o in p["observations"]:
            obs.append({
                "obs_id": o["obs_id"],
                "text": o["text"],
                "category": o.get("category", "STATE"),
                "person_id": p["person_id"],
                "person_name": p["name"],
            })
    return obs


def _resolve_speaker_name(speaker_id: str, session_data: Dict) -> str:
    """Convert person_id to display name if possible.

    MemHop turns use person_id (e.g., 'alice') as speaker.
    Some runners work better with full names. We keep the original
    since BaseRunner doesn't require specific name format.
    """
    return speaker_id
