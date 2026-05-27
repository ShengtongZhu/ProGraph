"""Shared test fixtures for CAM tests."""

from datetime import datetime, timedelta

import pytest

from prograph.models import CitationLog


def make_log(
    cited: list[str],
    retrieved: list[str] | None = None,
    session_id: str = "s1",
    timestamp: datetime | None = None,
    log_id: str | None = None,
) -> CitationLog:
    """Helper to create a CitationLog with sensible defaults."""
    if retrieved is None:
        retrieved = cited  # assume all cited were retrieved
    if timestamp is None:
        timestamp = datetime(2026, 1, 1)
    return CitationLog(
        log_id=log_id or f"log_{id(cited)}",
        query_id=f"q_{id(cited)}",
        query_text="test query",
        timestamp=timestamp,
        session_id=session_id,
        memory_ids_retrieved=retrieved,
        retrieval_scores={m: 0.8 for m in retrieved},
        memory_ids_cited=cited,
        response_text="test response",
    )
