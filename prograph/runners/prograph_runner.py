"""Residual Concept Memory — Self-Aware Compression with Residual Extraction.

Core innovation: During profile updates, the LLM simultaneously identifies
"compression residuals" — precision-critical facts that the narrative profile
cannot retain without becoming too long.

    Profile  = lossy compression (narrative summary, good for embedding retrieval)
    Residuals = compression residuals (exact dates, numbers, identity markers)
    Together  = lossless reconstruction (general-purpose memory)

Design choice — joint co-extraction:
  - Zero extra API cost: residuals are produced in the same LLM call as the profile update
  - Residuals are specifically what the profile compressed away (not arbitrary atomic facts)
  - Naturally concept-bound: each residual belongs to the concept being updated

Retrieval pipeline:
  1. Cosine: query vs profile embeddings → top-k concepts
  2. Name boost: +0.3 for entities mentioned in query
  3. Relevance-guided expansion via entity mentions in selected profiles
  4. Context assembly: each selected concept's profile + top-N query-relevant residuals
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from prograph.runners.base import BaseRunner


# ── Prompts ───────────────────────────────────────────────────────────────────

_IDENTIFY_CONCEPTS_SYSTEM = """Given this conversation, list all important entities discussed.
Include: person names, organizations, places, events, pets, projects — anything worth tracking.
Return a JSON array of objects: [{"name": "...", "type": "person|org|place|event|other"}]
Only include entities with substantial information in the conversation."""

_IDENTIFY_CONCEPTS_USER = """Conversation:
{conversation}

Entities (JSON array):"""


_PROFILE_UPDATE_SYSTEM = """You are maintaining a knowledge profile for a specific entity.
The conversation input may begin with a "[Session date: ...]" line giving the absolute date
when the conversation took place. Use this session date to resolve any relative time
expressions ("yesterday", "last week", "next month", "two days ago", "last Sunday", etc.)
into absolute dates. Always store the resolved absolute date in both the profile and residuals,
never the relative phrase.

Do TWO things in one response:

1. PROFILE: Update the narrative profile to incorporate new information.
   - Include ALL known facts, relationships, attributes, and events.
   - Keep it concise but comprehensive. Preserve existing info unless contradicted.
   - Write in third person.
   - Convert relative dates to absolute dates using the session date.

2. RESIDUALS: List specific facts from the NEW conversation that a summary
   might simplify or lose. Include ANY of these:
   - Exact dates or times, ABSOLUTE form only (e.g., "7 May 2023", "the Sunday before 25 May 2023")
     Never write "yesterday" / "last week" / "next month"; compute the date from the session date.
   - Specific numbers, counts, or quantities (e.g., "3 children", "visited 2 times", "$85K")
   - Proper names of things: book titles, song/album names, band/artist names, artwork
     titles, restaurant names, event names (e.g., 'read "Becoming Nicole"')
   - Identity and personal status: gender identity, relationship status, dietary
     restrictions, disabilities (e.g., "transgender woman", "single", "vegetarian")
   - Specific items in a list: instruments played, hobbies practiced, places visited,
     types of objects made (e.g., "made bowls and a cup at pottery class")
   - Cross-person facts: recommendations, gifts, shared experiences
     (e.g., "Melanie read 'Becoming Nicole' on Caroline's recommendation")
   - State changes: before/after transitions (e.g., "quit TechCorp, joined Google")
   Each residual must be a self-contained statement including the entity name.
   If no such facts exist in this conversation, write NONE.

OUTPUT FORMAT (follow exactly):
PROFILE:
[updated profile text]

RESIDUALS:
- [fact 1]
- [fact 2]"""

_PROFILE_UPDATE_USER = """Entity: {entity_name} (type: {entity_type})

Current profile:
{current_profile}

New conversation:
{conversation}

Output (PROFILE then RESIDUALS):"""


_ANSWER_SYSTEM = """Answer the question using the entity information below.
Each entity has a Profile (narrative summary) and Verified Facts (precise details).
IMPORTANT: Verified Facts are extracted directly from conversations and override
the profile when they conflict. Always check Verified Facts first.
Give a short, specific answer (a name, date, number, or fact).
If you cannot answer, say "I don't know"."""

_ANSWER_USER = """{context}

Question: {question}

Answer:"""


# ── Parsing ───────────────────────────────────────────────────────────────────

def _parse_concepts(response: str) -> List[Dict[str, str]]:
    """Parse concept list from LLM response."""
    response = response.strip()
    try:
        result = json.loads(response)
        if isinstance(result, list):
            return [c for c in result if isinstance(c, dict) and "name" in c]
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r'\[.*\]', response, re.DOTALL)
    if m:
        try:
            result = json.loads(m.group())
            if isinstance(result, list):
                return [c for c in result if isinstance(c, dict) and "name" in c]
        except (json.JSONDecodeError, TypeError):
            pass
    return []


def _parse_profile_and_residuals(response: str) -> Tuple[str, List[str]]:
    """Parse combined PROFILE + RESIDUALS output from LLM.

    Returns (profile_text, residual_list).
    Fallback: if format not recognized, treat entire response as profile.
    """
    response = response.strip()

    # Try to split on RESIDUALS: marker
    residuals_pattern = re.compile(r'\nRESIDUALS?\s*:', re.IGNORECASE)
    match = residuals_pattern.search(response)

    if not match:
        # No RESIDUALS section — fallback to pure profile
        profile = response
        # Strip PROFILE: prefix if present
        profile = re.sub(r'^PROFILE\s*:\s*\n?', '', profile, flags=re.IGNORECASE).strip()
        return profile, []

    profile_part = response[:match.start()].strip()
    residuals_part = response[match.end():].strip()

    # Clean profile: remove PROFILE: prefix
    profile_part = re.sub(r'^PROFILE\s*:\s*\n?', '', profile_part, flags=re.IGNORECASE).strip()

    # Parse residuals: extract bullet points
    if residuals_part.upper().startswith('NONE') or not residuals_part:
        return profile_part, []

    residuals = []
    for line in residuals_part.split('\n'):
        line = line.strip()
        # Strip bullet markers
        line = re.sub(r'^[-*•]\s*', '', line).strip()
        if line and len(line) > 10 and not line.upper().startswith('NONE'):
            residuals.append(line)

    return profile_part, residuals


# ── Runner ────────────────────────────────────────────────────────────────────

class ProGraphRunner(BaseRunner):
    """Memory system with concept profiles + compression residuals.

    Write: session → identify concepts → update profiles + extract residuals
    Read:  Stage 1 profile cosine → Stage 2 relevance-guided expansion
           → Stage 3 residual-augmented context → LLM answers
    """

    def __init__(
        self,
        llm_client: Callable[[str, str], str],
        embed_fn: Callable[[List[str]], np.ndarray],
        top_k_profiles: int = 5,
        expansion_relevance_threshold: float = 0.2,
        max_expansion_hops: int = 5,
        residual_dedup_threshold: float = 0.9,
        known_entities: List[Dict[str, str]] = None,
        # Ablation flags
        use_residuals_in_context: bool = True,
        use_expansion: bool = True,
    ):
        self.llm_client = llm_client
        self.embed_fn = embed_fn
        self.use_residuals_in_context = use_residuals_in_context
        self.use_expansion = use_expansion
        self.top_k_profiles = top_k_profiles
        self.expansion_relevance_threshold = expansion_relevance_threshold
        self.max_expansion_hops = max_expansion_hops
        self.residual_dedup_threshold = residual_dedup_threshold

        # ── Semantic Layer (concept profiles) ──
        self._profiles: Dict[str, str] = {}
        self._display_names: Dict[str, str] = {}
        self._concept_types: Dict[str, str] = {}
        self._profile_embeddings: Dict[str, np.ndarray] = {}

        # ── Residual Layer (compression residuals) ──
        self._residuals: Dict[str, List[str]] = {}           # concept_key → [text, ...]
        self._residual_embeddings: Dict[str, np.ndarray] = {}  # concept_key → (N, D)

        # ── Shared ──
        self._known_names: List[str] = []
        self._session_count = 0

        if known_entities:
            for e in known_entities:
                name = e.get("name", "")
                norm = self._normalize(name)
                self._display_names[norm] = name
                self._concept_types[norm] = e.get("type", "person")
                self._known_names.append(name)

    def _normalize(self, name: str) -> str:
        return name.strip().lower()

    def _find_names_in_text(self, text: str) -> List[str]:
        """Find known entity names mentioned in text."""
        text_lower = text.lower()
        found = []
        for name in self._known_names:
            if name.lower() in text_lower:
                found.append(name)
            else:
                first = name.split()[0].lower()
                if len(first) > 2 and re.search(r'\b' + re.escape(first) + r'\b', text_lower):
                    found.append(name)
        return found

    def _update_profile_embedding(self, concept_key: str):
        profile = self._profiles.get(concept_key, "")
        if profile:
            self._profile_embeddings[concept_key] = self.embed_fn([profile])[0]

    def _is_duplicate_residual(self, concept_key: str, new_embed: np.ndarray) -> bool:
        """Check if residual is too similar to existing ones for this concept."""
        existing = self._residual_embeddings.get(concept_key)
        if existing is None or len(existing) == 0:
            return False
        new_norm = new_embed / (np.linalg.norm(new_embed) + 1e-9)
        ex_norm = existing / (np.linalg.norm(existing, axis=1, keepdims=True) + 1e-9)
        sims = (ex_norm @ new_norm).flatten()
        return float(np.max(sims)) > self.residual_dedup_threshold

    def _add_residual(self, concept_key: str, text: str, embed: np.ndarray):
        """Add a residual to the concept's residual store.

        No cap — residuals are cheap (~384 floats each) and early-session
        identity facts must never be evicted. Query-relevant filtering at
        answer time controls context size.
        """
        if concept_key not in self._residuals:
            self._residuals[concept_key] = []

        self._residuals[concept_key].append(text)
        existing = self._residual_embeddings.get(concept_key)
        if existing is None or len(existing) == 0:
            self._residual_embeddings[concept_key] = embed.reshape(1, -1)
        else:
            self._residual_embeddings[concept_key] = np.vstack([existing, embed.reshape(1, -1)])

    # ── Write Path ────────────────────────────────────────────────────────────

    def ingest_session(self, session_turns: List[Dict[str, Any]]) -> None:
        """Identify concepts, update profiles, extract compression residuals."""
        self._session_count += 1
        if not session_turns:
            return

        session_date = session_turns[0].get("timestamp", "") if session_turns else ""

        conv_lines = []
        if session_date:
            conv_lines.append(f"[Session date: {session_date}]")
        for t in session_turns:
            conv_lines.append(f"{t.get('speaker', '?')}: {t.get('text', '')}")
        conversation = "\n".join(conv_lines)

        # ── Step 1: Identify concepts ──
        raw = self.llm_client(
            _IDENTIFY_CONCEPTS_SYSTEM,
            _IDENTIFY_CONCEPTS_USER.format(conversation=conversation),
        )
        concepts = _parse_concepts(raw)

        # Also detect known entities in text
        for name in self._find_names_in_text(conversation):
            norm = self._normalize(name)
            if not any(self._normalize(c.get("name", "")) == norm for c in concepts):
                concepts.append({"name": name, "type": self._concept_types.get(norm, "person")})

        # ── Step 2: Update profile + extract residuals for each concept ──
        for concept in concepts:
            name = concept.get("name", "").strip()
            if not name or len(name) < 2:
                continue
            ctype = concept.get("type", "other")
            norm = self._normalize(name)

            # Register
            if name not in self._known_names:
                self._known_names.append(name)
            self._display_names[norm] = name
            self._concept_types[norm] = ctype

            current = self._profiles.get(norm, "No profile yet.")

            # Single LLM call: profile update + residual extraction
            response = self.llm_client(
                _PROFILE_UPDATE_SYSTEM,
                _PROFILE_UPDATE_USER.format(
                    entity_name=name,
                    entity_type=ctype,
                    current_profile=current,
                    conversation=conversation,
                ),
            ).strip()

            profile_text, residuals = _parse_profile_and_residuals(response)

            # Update profile
            if profile_text and len(profile_text) > 20:
                self._profiles[norm] = profile_text
                self._update_profile_embedding(norm)

            # Store residuals with dedup
            if residuals:
                residual_embeds = self.embed_fn(residuals)
                for i, r_text in enumerate(residuals):
                    r_embed = residual_embeds[i]
                    if not self._is_duplicate_residual(norm, r_embed):
                        self._add_residual(norm, r_text, r_embed)

        total_residuals = sum(len(v) for v in self._residuals.values())
        print(f"    [ProGraph] session {self._session_count}: "
              f"{len(self._profiles)} profiles, {total_residuals} residuals", flush=True)

    # ── Read Path ─────────────────────────────────────────────────────────────

    def answer_question(self, question: str, top_k: int = 10, **kwargs) -> str:
        """Retrieve via profiles, enrich with residuals, answer."""
        if not self._profiles:
            return self.llm_client("", f"Question: {question}\nAnswer: I don't know")

        q_embed = self.embed_fn([question])[0]
        q_norm = q_embed / (np.linalg.norm(q_embed) + 1e-9)

        # ── Step 1: Score all profiles by cosine ──
        scores: Dict[str, float] = {}
        for key, p_embed in self._profile_embeddings.items():
            p_norm = p_embed / (np.linalg.norm(p_embed) + 1e-9)
            cos = float(np.dot(q_norm, p_norm))
            scores[key] = cos

        # ── Step 2: Name boost ──
        mentioned = self._find_names_in_text(question)
        for name in mentioned:
            norm = self._normalize(name)
            if norm in scores:
                scores[norm] += 0.3

        # ── Step 3: Select top profiles ──
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        selected_keys: Set[str] = set()
        for key, score in ranked[:self.top_k_profiles]:
            selected_keys.add(key)

        # ── Step 4: Relevance-guided expansion ──
        # At each hop, expand to entities mentioned in selected profiles,
        # but only continue if at least one new profile is relevant to the query.
        expansion_hops = self.max_expansion_hops if self.use_expansion else 0
        for _hop in range(expansion_hops):
            expansion_keys: Set[str] = set()
            best_new_score = 0.0
            for key in selected_keys:
                profile = self._profiles.get(key, "")
                referenced = self._find_names_in_text(profile)
                for name in referenced:
                    norm = self._normalize(name)
                    if norm in self._profiles and norm not in selected_keys:
                        p_embed = self._profile_embeddings.get(norm)
                        if p_embed is not None:
                            p_norm = p_embed / (np.linalg.norm(p_embed) + 1e-9)
                            score = float(np.dot(q_norm, p_norm))
                            if score > best_new_score:
                                best_new_score = score
                        expansion_keys.add(norm)
            if not expansion_keys or best_new_score < self.expansion_relevance_threshold:
                break
            selected_keys.update(expansion_keys)

        # ── Step 5: Build integrated per-concept context ──
        # Each concept shows profile + top-N most relevant residuals together,
        # so the LLM sees corrections/details right next to the profile.
        max_residuals_per_concept_in_context = 8

        context_parts = []
        for key in selected_keys:
            display = self._display_names.get(key, key)
            profile = self._profiles.get(key, "")
            if not profile:
                continue

            part = f"=== {display} ===\n{profile}"

            # Select top-N most query-relevant residuals for this concept
            concept_residuals = self._residuals.get(key, [])
            r_embeds = self._residual_embeddings.get(key)
            if self.use_residuals_in_context and concept_residuals and r_embeds is not None and len(r_embeds) > 0:
                r_norm = r_embeds / (np.linalg.norm(r_embeds, axis=1, keepdims=True) + 1e-9)
                r_scores = (r_norm @ q_norm).flatten()
                # Rank and pick top-N
                indices = np.argsort(-r_scores)[:max_residuals_per_concept_in_context]
                selected_residuals = [concept_residuals[i] for i in indices if i < len(concept_residuals)]
                if selected_residuals:
                    part += "\nVerified Facts:"
                    for r in selected_residuals:
                        part += f"\n- {r}"

            context_parts.append(part)

        if not context_parts:
            return self.llm_client("", f"Question: {question}\nAnswer: I don't know")

        context = "\n\n".join(context_parts)
        return self.llm_client(
            _ANSWER_SYSTEM,
            _ANSWER_USER.format(context=context, question=question),
        )

    # ── Interface ─────────────────────────────────────────────────────────────

    def get_memory_count(self) -> int:
        return len(self._profiles)

    def get_residual_count(self) -> int:
        return sum(len(v) for v in self._residuals.values())

    def reset(self) -> None:
        self._profiles.clear()
        self._display_names.clear()
        self._concept_types.clear()
        self._profile_embeddings.clear()
        self._residuals.clear()
        self._residual_embeddings.clear()
        self._known_names.clear()
        self._session_count = 0
