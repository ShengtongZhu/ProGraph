"""Memory extraction with two modes: Mem0 baseline and CAM enhanced.

Mem0 mode: Original prompts copied verbatim from Mem0 source.
CAM mode: Self-contained extraction with coreference resolution,
  time anchoring, semantic time, and type classification.
  Inspired by SimpleMem (coreference + time), TSM (semantic time),
  and OpenViking (type-dependent lifecycle).

Mem0 source: https://github.com/mem0ai/mem0/blob/main/mem0/configs/prompts.py
"""

# ============================================================================
# Memory extraction module —— two-stage pipeline (paper §3.1-3.2)
# ============================================================================
# Stage 1 (extraction): extract facts from conversation
#   - mem0 mode: uses Mem0's original FACT_RETRIEVAL_PROMPT (returns List[str])
#   - cam mode: uses CAM_EXTRACTION_PROMPT with 4 enhancements (returns List[Dict]):
#     (1) Coreference resolution — replace he/she/it with entity names (inspired by SimpleMem)
#     (2) Time anchoring — convert "last Friday"/"next month" to absolute dates (inspired by SimpleMem)
#     (3) Semantic time — record when the event actually happened, not when it was discussed (inspired by TSM)
#     (4) Type classification — three-way PROFILE/STATE/EVENT (inspired by OpenViking lifecycle)
#
# Stage 2 (decision): compare new facts against existing memories, LLM decides ADD/UPDATE/DELETE/NONE
#   - Uses Mem0's DEFAULT_UPDATE_MEMORY_PROMPT (shared across both modes)
#   - cam mode appends TYPE_AWARE_RULES (EVENT cannot be modified/deleted)
#
# fact_metadata propagation path:
#   extract_memories() → decide_memory_actions() → the runner.apply_actions()
#   category and semantic_time are passed through the pipeline and ultimately written into the memory store
# ============================================================================

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import numpy as np


# ─── Stage 1: Mem0's FACT_RETRIEVAL_PROMPT (verbatim) ───
# [Source] mem0/configs/prompts.py, copied verbatim
# CAM's mem0 mode uses this prompt directly as a baseline to ensure fair comparison

FACT_RETRIEVAL_PROMPT = """You are a Personal Information Organizer, specialized in accurately storing facts, user memories, and preferences. Your primary role is to extract relevant pieces of information from conversations and organize them into distinct, manageable facts. This allows for easy retrieval and personalization in future interactions. Below are the types of information you need to focus on and the detailed instructions on how to handle the input data.

Types of Information to Remember:

1. Store Personal Preferences: Keep track of likes, dislikes, and specific preferences in various categories such as food, products, activities, and entertainment.
2. Maintain Important Personal Details: Remember significant personal information like names, relationships, and important dates.
3. Track Plans and Intentions: Note upcoming events, trips, goals, and any plans the user has shared.
4. Remember Activity and Service Preferences: Recall preferences for dining, travel, hobbies, and other services.
5. Monitor Health and Wellness Preferences: Keep a record of dietary restrictions, fitness routines, and other wellness-related information.
6. Store Professional Details: Remember job titles, work habits, career goals, and other professional information.
7. Miscellaneous Information Management: Keep track of favorite books, movies, brands, and other miscellaneous details that the user shares.

Here are some few shot examples:

Input: Hi.
Output: {{"facts" : []}}

Input: There are branches in trees.
Output: {{"facts" : []}}

Input: Hi, I am looking for a restaurant in San Francisco.
Output: {{"facts" : ["Looking for a restaurant in San Francisco"]}}

Input: Yesterday, I had a meeting with John at 3pm. We discussed the new project.
Output: {{"facts" : ["Had a meeting with John at 3pm", "Discussed the new project"]}}

Input: Hi, my name is John. I am a software engineer.
Output: {{"facts" : ["Name is John", "Is a Software engineer"]}}

Input: Me favourite movies are Inception and Interstellar.
Output: {{"facts" : ["Favourite movies are Inception and Interstellar"]}}

Return the facts and preferences in a json format as shown above.

Remember the following:
- Today's date is {today}.
- Do not return anything from the custom few shot example prompts provided above.
- If you do not find anything relevant in the below conversation, you can return an empty list corresponding to the "facts" key.
- Create the facts based on the user and assistant messages only. Do not pick anything from the system messages.
- Make sure to return the response in the format mentioned in the examples. The response should be in json with a key as "facts" and corresponding value will be a list of strings.

Following is a conversation between the user and the assistant. You have to extract the relevant facts and preferences about the user, if any, from the conversation and return them in the json format as shown above.
You should detect the language of the user input and record the facts in the same language.

{conversation}"""


# ─── Stage 1 (CAM): enhanced extraction prompt ───
# Four enhancements in CAM_EXTRACTION_PROMPT (vs. Mem0's FACT_RETRIEVAL_PROMPT):
#   1. Coreference resolution (rule 1): mandatory replacement of all pronouns
#   2. Time anchoring (rule 2): mandatory conversion of relative times to absolute dates
#   3. Semantic time (rule 3): distinguish "time of utterance" from "time of event"
#   4. Type classification (rule 4): three-way PROFILE/STATE/EVENT
# These enhancements make each memory self-contained (understandable without context)
# and provide metadata for later EVENT protection and lifecycle management.

CAM_EXTRACTION_PROMPT = """You are a Personal Information Organizer, specialized in accurately storing facts, user memories, and preferences. Your primary role is to extract ALL relevant pieces of information from conversations and organize them into distinct, manageable facts.

Types of Information to Extract (be thorough — extract EVERY relevant fact):

1. Personal Preferences: likes, dislikes, specific preferences (food, products, activities, entertainment)
2. Personal Details: names, relationships, important dates, identity information
3. Plans and Intentions: upcoming events, trips, goals, plans
4. Activities and Hobbies: dining, travel, hobbies, creative activities, sports
5. Health and Wellness: dietary restrictions, fitness routines, mental health
6. Professional Details: job titles, career goals, work habits
7. Relationships and Social: friendships, family, social groups, community involvement
8. Experiences and Events: things that happened, places visited, milestones

For EACH fact:
- Replace ALL pronouns with actual names (he/she/they → the person's name)
- Convert relative times to absolute dates using today's date ({today})
  Example: "last year" → the actual year; "next month" → the actual month
- Classify as: PROFILE (identity info), STATE (current status that can change), or EVENT (something that happened)
- If the fact references a specific time period, include semantic_time

Output format (JSON):
{{
    "facts": [
        {{"text": "Caroline attended a LGBTQ support group on May 7, 2023", "category": "EVENT", "semantic_time": "2023-05-07"}},
        {{"text": "Melanie enjoys painting landscapes", "category": "STATE", "semantic_time": null}},
        {{"text": "Caroline is a transgender woman", "category": "PROFILE", "semantic_time": null}}
    ]
}}

IMPORTANT:
- Today's date is {today}.
- Extract ALL facts, not just the most important ones. More is better than fewer.
- Every fact must be self-contained with explicit names (no pronouns, no "the user").
- If unsure about the category, use STATE as the default.
- Detect the language of the input and record facts in the same language.

{conversation}"""


# ─── Stage 1 (CAM): type-aware rules for Stage 2 ───
# TYPE_AWARE_RULES is appended to the end of the prompt in cam-mode decide_memory_actions()
# Purpose: let the LLM consider memory type when making ADD/UPDATE/DELETE decisions
# - EVENT cannot be modified/deleted (events already happened and are irreversible)
# - STATE updates should preserve the change trajectory (e.g. "moved from Beijing to Shanghai" rather than just "lives in Shanghai")
# - PROFILE additions are merged into a single comprehensive entry

TYPE_AWARE_RULES = """

Additional rules based on memory type:
- If an existing memory is an EVENT (historical occurrence), do NOT update or delete it. Events are immutable — they happened and cannot un-happen. Use NONE for events.
- If an existing memory is a STATE (current status like location, preference, job) and new information contradicts it, capture the CHANGE in the updated text (e.g., "Alice moved from Beijing to Shanghai" instead of just "Alice lives in Shanghai"). Preserve the transition context.
- If an existing memory is a PROFILE (identity info) and new information adds detail, MERGE them into one comprehensive entry.
"""


# ─── Stage 2: Mem0's DEFAULT_UPDATE_MEMORY_PROMPT (verbatim) ───
# [Source] mem0/configs/prompts.py, copied verbatim
# CAM and Mem0 share the same decision prompt; the only difference is that cam mode appends TYPE_AWARE_RULES

DEFAULT_UPDATE_MEMORY_PROMPT = """You are a smart memory manager which controls the memory of a system.
You can perform four operations: (1) add into the memory, (2) update the memory, (3) delete from the memory, and (4) no change.

Based on the above four operations, the memory will change.

Compare newly retrieved facts with the existing memory. For each new fact, decide whether to:
- ADD: Add it to the memory as a new element
- UPDATE: Update an existing memory element
- DELETE: Delete an existing memory element
- NONE: Make no change (if the fact is already present or irrelevant)

There are specific guidelines to select which operation to perform:

1. **Add**: If the retrieved facts contain new information not present in the memory, then you have to add it by generating a new ID in the id field.
- **Example**:
    - Old Memory:
        [
            {{
                "id" : "0",
                "text" : "User is a software engineer"
            }}
        ]
    - Retrieved facts: ["Name is John"]
    - New Memory:
        {{
            "memory" : [
                {{
                    "id" : "0",
                    "text" : "User is a software engineer",
                    "event" : "NONE"
                }},
                {{
                    "id" : "1",
                    "text" : "Name is John",
                    "event" : "ADD"
                }}
            ]

        }}

2. **Update**: If the retrieved facts contain information that is already present in the memory but the information is totally different, then you have to update it.
If the retrieved fact contains information that conveys the same thing as the elements present in the memory, then you have to keep the fact which has the most information.
Example (a) -- if the memory contains "User likes to play cricket" and the retrieved fact is "Loves to play cricket with friends", then update the memory with the retrieved facts.
Example (b) -- if the memory contains "Likes cheese pizza" and the retrieved fact is "Loves cheese pizza", then you do not need to update it because they convey the same information.
If the direction is to update the memory, then you have to update it.
Please keep in mind while updating you have to keep the same ID.
Please note to return the IDs in the output from the input IDs only and do not generate any new ID.
- **Example**:
    - Old Memory:
        [
            {{
                "id" : "0",
                "text" : "I really like cheese pizza"
            }},
            {{
                "id" : "1",
                "text" : "User is a software engineer"
            }},
            {{
                "id" : "2",
                "text" : "User likes to play cricket"
            }}
        ]
    - Retrieved facts: ["Loves chicken pizza", "Loves to play cricket with friends"]
    - New Memory:
        {{
        "memory" : [
                {{
                    "id" : "0",
                    "text" : "Loves cheese and chicken pizza",
                    "event" : "UPDATE",
                    "old_memory" : "I really like cheese pizza"
                }},
                {{
                    "id" : "1",
                    "text" : "User is a software engineer",
                    "event" : "NONE"
                }},
                {{
                    "id" : "2",
                    "text" : "Loves to play cricket with friends",
                    "event" : "UPDATE",
                    "old_memory" : "User likes to play cricket"
                }}
            ]
        }}


3. **Delete**: If the retrieved facts contain information that contradicts the information present in the memory, then you have to delete it. Or if the direction is to delete the memory, then you have to delete it.
Please note to return the IDs in the output from the input IDs only and do not generate any new ID.
- **Example**:
    - Old Memory:
        [
            {{
                "id" : "0",
                "text" : "Name is John"
            }},
            {{
                "id" : "1",
                "text" : "Loves cheese pizza"
            }}
        ]
    - Retrieved facts: ["Dislikes cheese pizza"]
    - New Memory:
        {{
        "memory" : [
                {{
                    "id" : "0",
                    "text" : "Name is John",
                    "event" : "NONE"
                }},
                {{
                    "id" : "1",
                    "text" : "Loves cheese pizza",
                    "event" : "DELETE"
                }}
        ]
        }}

4. **No Change**: If the retrieved facts contain information that is already present in the memory, then you do not need to make any changes.
- **Example**:
    - Old Memory:
        [
            {{
                "id" : "0",
                "text" : "Name is John"
            }},
            {{
                "id" : "1",
                "text" : "Loves cheese pizza"
            }}
        ]
    - Retrieved facts: ["Name is John"]
    - New Memory:
        {{
        "memory" : [
                {{
                    "id" : "0",
                    "text" : "Name is John",
                    "event" : "NONE"
                }},
                {{
                    "id" : "1",
                    "text" : "Loves cheese pizza",
                    "event" : "NONE"
                }}
            ]
        }}"""


def extract_memories(
    conversation_turns: List[Dict[str, Any]],
    llm_client: Callable[[str, str], str],
    system_prompt: str = "You are a Personal Information Organizer.",
    extraction_prompt: Optional[str] = None,
    extraction_method: str = "mem0",
    conversation_date: Optional[str] = None,
) -> List:
    """Stage 1: Extract factual memories.

    Args:
        conversation_turns: List of {speaker, text, ...} dicts.
        llm_client: Callable(system_prompt, user_prompt) -> response_text.
        system_prompt: System prompt for the LLM.
        extraction_prompt: User prompt template override.
        extraction_method: "mem0" (plain strings) or "cam" (typed dicts).
        conversation_date: Date string for time anchoring (e.g., "2023-06-09").
            If None, falls back to datetime.now(). CAM mode should always pass this
            to avoid anchoring relative times to the wrong date.

    Returns:
        List[str] for mem0 mode.
        List[Dict] with keys (text, category, semantic_time) for cam mode.
    """
    # The extraction_method switch controls which extraction pipeline is used:
    # - "cam": use CAM_EXTRACTION_PROMPT (enhanced version), returns List[Dict] with metadata
    # - "mem0": use FACT_RETRIEVAL_PROMPT (baseline version), returns plain List[str]
    if not conversation_turns:
        return []

    conv_text = _format_conversation(conversation_turns)
    # Time anchoring: use the conversation's own date, not the system's current date.
    # LoCoMo conversations happened in 2023; using a 2026 "today" would make "last year" resolve to 2025 instead of 2022.
    today = conversation_date or datetime.now().strftime("%Y-%m-%d")

    if extraction_method == "cam" and extraction_prompt is None:
        prompt = CAM_EXTRACTION_PROMPT
        user_prompt = prompt.format(conversation=conv_text, today=today)
        response = llm_client(system_prompt, user_prompt)
        return _parse_cam_extraction_response(response)
    else:
        prompt = extraction_prompt or FACT_RETRIEVAL_PROMPT
        user_prompt = prompt.format(conversation=conv_text, today=today)
        response = llm_client(system_prompt, user_prompt)
        return _parse_extraction_response(response)


def decide_memory_actions(
    new_facts: List[str],
    existing_memories: List[Dict[str, str]],
    llm_client: Callable[[str, str], str],
    extraction_method: str = "mem0",
    fact_metadata: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Stage 2: LLM decides ADD/UPDATE/DELETE/NONE using Mem0's prompt.

    Uses Mem0's DEFAULT_UPDATE_MEMORY_PROMPT with the same format:
    - Integer IDs (not UUIDs) to prevent LLM hallucination
    - Mem0's get_update_memory_messages() format
    - When extraction_method="cam", appends TYPE_AWARE_RULES

    Args:
        new_facts: Newly extracted fact strings.
        existing_memories: List of {mem_id, text} dicts (pre-filtered by similarity).
        llm_client: Callable(system_prompt, user_prompt) -> response_text.
        extraction_method: "mem0" or "cam" (controls type-aware rules).
        fact_metadata: Optional list of dicts with category/semantic_time per fact.

    Returns:
        List of action dicts with keys: fact_index, action, new_memory, target_id,
        and optionally category, semantic_time.
    """
    # Why use integer IDs ("0","1","2") instead of real mem_ids (e.g. "mem_0003"):
    # the LLM tends to "hallucinate" nonexistent UUIDs in long prompts, but integer IDs are simple and controllable.
    # After parsing, id_mapping converts them back to real mem_ids.
    if not new_facts:
        return []

    if not existing_memories:
        actions = []
        for i, fact in enumerate(new_facts):
            entry: Dict[str, Any] = {"fact_index": i, "action": "ADD", "new_memory": fact}
            if fact_metadata and i < len(fact_metadata):
                entry["category"] = fact_metadata[i].get("category", "STATE")
                entry["semantic_time"] = fact_metadata[i].get("semantic_time")
            actions.append(entry)
        return actions

    # Build a Mem0-style integer-indexed memory list (prevents the LLM from hallucinating UUIDs)
    id_mapping = {}  # mapping table "0" -> "mem_0001"
    retrieved_old_memory_dict = []
    for idx, m in enumerate(existing_memories):
        id_mapping[str(idx)] = m["mem_id"]
        retrieved_old_memory_dict.append({"id": str(idx), "text": m["text"]})

    # Build the prompt using Mem0's get_update_memory_messages format
    if retrieved_old_memory_dict:
        current_memory_part = f"""
    Below is the current content of my memory which I have collected till now. You have to update it in the following format only:

    ```
    {json.dumps(retrieved_old_memory_dict, indent=2)}
    ```

    """
    else:
        current_memory_part = """
    Current memory is empty.

    """

    user_prompt = f"""{DEFAULT_UPDATE_MEMORY_PROMPT}

    {current_memory_part}

    The new retrieved facts are mentioned in the triple backticks. You have to analyze the new retrieved facts and determine whether these facts should be added, updated, or deleted in the memory.

    ```
    {json.dumps(new_facts)}
    ```

    You must return your response in the following JSON structure only:

    {{
        "memory" : [
            {{
                "id" : "<ID of the memory>",
                "text" : "<Content of the memory>",
                "event" : "<Operation to be performed>",
                "old_memory" : "<Old memory content>"
            }},
            ...
        ]
    }}

    Follow the instruction mentioned below:
    - Do not return anything from the custom few shot prompts provided above.
    - If the current memory is empty, then you have to add the new retrieved facts to the memory.
    - You should return the updated memory in only JSON format as shown below. The memory key should be the same if no changes are made.
    - If there is an addition, generate a new key and add the new memory corresponding to it.
    - If there is a deletion, the memory key-value pair should be removed from the memory.
    - If there is an update, the ID key should remain the same and only the value needs to be updated.

    Do not return anything except the JSON format.
    """

    # cam mode: append type-aware lifecycle rules (EVENT cannot be modified/deleted)
    if extraction_method == "cam":
        user_prompt += TYPE_AWARE_RULES

    response = llm_client(
        "You are a smart memory manager. Output only valid JSON.",
        user_prompt,
    )

    actions = _parse_mem0_update_response(response, new_facts, id_mapping)

    # Propagate category/semantic_time from fact_metadata to ADD-type actions
    # so the runner.apply_actions() can write the metadata into the memory store
    if fact_metadata:
        for action in actions:
            if action["action"] == "ADD":
                fi = action.get("fact_index", -1)
                if 0 <= fi < len(fact_metadata):
                    action["category"] = fact_metadata[fi].get("category", "STATE")
                    action["semantic_time"] = fact_metadata[fi].get("semantic_time")

    return actions



def find_similar_memories(
    new_facts: List[str],
    existing_memories: List[Dict[str, str]],
    existing_embeddings: np.ndarray,
    embed_fn: Callable[[List[str]], np.ndarray],
    top_k: int = 5,
    sim_threshold: float = 0.3,
) -> List[Dict[str, str]]:
    """Find existing memories similar to any new fact (for Stage 2 context).

    Returns a deduplicated list of existing memories that are
    semantically close to at least one new fact.
    """
    # Purpose: provide relevant existing memories as context for the Stage 2 LLM decision.
    # Selection logic: for each new fact, take the top_k similar existing memories (cosine >= sim_threshold).
    # The result is deduplicated before being returned.
    if not new_facts or len(existing_embeddings) == 0:
        return []

    new_embeddings = embed_fn(new_facts)

    new_norm = new_embeddings / (
        np.linalg.norm(new_embeddings, axis=1, keepdims=True) + 1e-9
    )
    existing_norm = existing_embeddings / (
        np.linalg.norm(existing_embeddings, axis=1, keepdims=True) + 1e-9
    )

    similarities = new_norm @ existing_norm.T  # (N_new x M_existing)

    # Collect unique existing memory indices above threshold
    candidate_indices: set = set()
    for i in range(len(new_facts)):
        row = similarities[i]
        top_indices = np.argsort(-row)[:top_k]
        for idx in top_indices:
            if row[idx] >= sim_threshold:
                candidate_indices.add(int(idx))

    return [existing_memories[i] for i in sorted(candidate_indices)]


def _format_conversation(turns: List[Dict[str, Any]]) -> str:
    """Format conversation turns as readable text."""
    lines = []
    for turn in turns:
        speaker = turn.get("speaker", "Unknown")
        text = turn.get("text", "")
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def _parse_cam_extraction_response(response: str) -> List[Dict[str, Any]]:
    """Parse CAM-mode extraction response to get typed fact list.

    Expected format: {"facts": [{"text": ..., "category": ..., "semantic_time": ...}]}
    Falls back to plain string parsing with defaults on failure.
    """
    # Parse the CAM-enhanced extraction JSON output, with fault tolerance:
    # - category must be one of PROFILE/STATE/EVENT, otherwise defaults to STATE
    # - If the LLM outputs a plain string list (backward compatibility), it's also handled
    # - On full parse failure, fall back to line-by-line text parsing
    valid_categories = {"PROFILE", "STATE", "EVENT"}

    try:
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(response[start:end])
            if isinstance(data, dict) and "facts" in data:
                facts = data["facts"]
                result = []
                for f in facts:
                    if isinstance(f, dict) and "text" in f:
                        text = f["text"]
                        if isinstance(text, str) and text.strip():
                            cat = f.get("category", "STATE")
                            if cat not in valid_categories:
                                cat = "STATE"
                            result.append({
                                "text": text.strip(),
                                "category": cat,
                                "semantic_time": f.get("semantic_time"),
                            })
                    elif isinstance(f, str) and f.strip():
                        # Backward compat: plain string in list
                        result.append({
                            "text": f.strip(),
                            "category": "STATE",
                            "semantic_time": None,
                        })
                return result
    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    # Fallback: treat as plain text, line-by-line
    plain = _parse_extraction_response(response)
    return [
        {"text": f, "category": "STATE", "semantic_time": None}
        for f in plain
    ]


def _parse_extraction_response(response: str) -> List[str]:
    """Parse LLM extraction response to get fact list."""
    try:
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(response[start:end])
            if isinstance(data, dict) and "facts" in data:
                return [f for f in data["facts"] if isinstance(f, str) and f.strip()]
    except (json.JSONDecodeError, KeyError):
        pass

    # Fallback: line-by-line parsing (stricter filtering)
    facts = []
    for line in response.strip().split("\n"):
        line = line.strip().lstrip("0123456789.-) ")
        if not line or len(line) <= 10:
            continue
        # Skip questions and instruction-like lines
        if line.endswith("?"):
            continue
        lower = line.lower()
        if lower.startswith(("note:", "important:", "remember:", "output:")):
            continue
        facts.append(line)
    return facts


def _parse_mem0_update_response(
    response: str,
    new_facts: List[str],
    id_mapping: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Parse Mem0-format update response.

    Mem0 returns: {"memory": [{"id": "0", "text": "...", "event": "UPDATE"}, ...]}
    We convert to our internal format with real mem_ids.
    """
    # Map Mem0-format LLM output (integer IDs) back to real mem_ids.
    # Fallback on parse failure: treat all new facts as ADD (conservative but safe).
    try:
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            data = json.loads(response[start:end])
            memory_list = data.get("memory", [])
            if isinstance(memory_list, list):
                validated = []
                add_idx = 0
                for item in memory_list:
                    if not isinstance(item, dict):
                        continue
                    event = item.get("event", "").upper()
                    if event not in ("ADD", "UPDATE", "DELETE", "NONE"):
                        continue

                    str_id = str(item.get("id", ""))
                    entry: Dict[str, Any] = {"action": event}

                    if event == "ADD":
                        entry["fact_index"] = add_idx
                        entry["new_memory"] = item.get("text", "")
                        add_idx += 1
                    elif event == "UPDATE":
                        real_id = id_mapping.get(str_id)
                        if real_id:
                            entry["fact_index"] = -1
                            entry["target_id"] = real_id
                            entry["new_memory"] = item.get("text", "")
                        else:
                            continue
                    elif event == "DELETE":
                        real_id = id_mapping.get(str_id)
                        if real_id:
                            entry["fact_index"] = -1
                            entry["target_id"] = real_id
                        else:
                            continue
                    else:  # NONE
                        continue

                    validated.append(entry)
                return validated
    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    # Fallback: treat all new facts as ADD
    return [
        {"fact_index": i, "action": "ADD", "new_memory": fact}
        for i, fact in enumerate(new_facts)
    ]
