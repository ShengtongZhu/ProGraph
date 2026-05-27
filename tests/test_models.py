"""Tests for CAM data models."""

from datetime import datetime

from prograph.models import CitationLog, EdgeData


def _log(cited: list[str]) -> CitationLog:
    return CitationLog(
        log_id="l1",
        query_id="q1",
        query_text="test",
        timestamp=datetime(2026, 1, 1),
        session_id="s1",
        memory_ids_retrieved=cited,
        retrieval_scores={m: 0.8 for m in cited},
        memory_ids_cited=cited,
        response_text="resp",
    )


class TestCitationPairs:
    def test_zero_cited(self):
        assert _log([]).citation_pairs == []

    def test_one_cited(self):
        assert _log(["mem_1"]).citation_pairs == []

    def test_two_cited(self):
        pairs = _log(["mem_1", "mem_2"]).citation_pairs
        assert len(pairs) == 1
        assert pairs[0] == ("mem_1", "mem_2")

    def test_three_cited(self):
        pairs = _log(["mem_a", "mem_b", "mem_c"]).citation_pairs
        assert len(pairs) == 3  # C(3,2)

    def test_five_cited(self):
        pairs = _log([f"mem_{i}" for i in range(5)]).citation_pairs
        assert len(pairs) == 10  # C(5,2)

    def test_pairs_are_sorted(self):
        """Each pair should have the smaller ID first."""
        pairs = _log(["mem_z", "mem_a"]).citation_pairs
        assert pairs[0] == ("mem_a", "mem_z")


class TestEdgeData:
    def test_defaults(self):
        e = EdgeData(
            mem_a="a", mem_b="b", co_cite_count=0, first_seen=datetime(2026, 1, 1)
        )
        assert e.last_seen is None
        assert e.sessions == set()
