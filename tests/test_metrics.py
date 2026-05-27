"""Tests for traditional NLP evaluation metrics."""

import numpy as np
import pytest

from prograph.metrics import (
    bleu1,
    compute_all_metrics,
    meteor,
    rouge2,
    rouge_l,
    sbert_similarity,
    token_f1,
    tokenize,
)


class TestTokenize:
    def test_basic(self):
        assert tokenize("Hello World") == ["hello", "world"]

    def test_punctuation(self):
        assert tokenize("Alice's dog, Bob!") == ["alice", "s", "dog", "bob"]

    def test_empty(self):
        assert tokenize("") == []
        assert tokenize("   ") == []


class TestTokenF1:
    def test_exact_match(self):
        assert token_f1("Alice works at Google", "Alice works at Google") == 1.0

    def test_no_overlap(self):
        assert token_f1("hello world", "foo bar") == 0.0

    def test_partial_overlap(self):
        # pred: [alice, works, at, google] (4)
        # ref:  [alice, is, at, google]    (4)
        # overlap: alice, at, google = 3
        # P = 3/4, R = 3/4, F1 = 3/4
        f1 = token_f1("Alice works at Google", "Alice is at Google")
        assert f1 == pytest.approx(0.75)

    def test_both_empty(self):
        assert token_f1("", "") == 1.0

    def test_pred_empty(self):
        assert token_f1("", "some text here") == 0.0

    def test_ref_empty(self):
        assert token_f1("some text here", "") == 0.0


class TestBLEU1:
    def test_exact_match(self):
        assert bleu1("the cat sat", "the cat sat") == 1.0

    def test_no_overlap(self):
        assert bleu1("hello world", "foo bar") == 0.0

    def test_brevity_penalty(self):
        # pred shorter than ref → BP < 1
        score_short = bleu1("cat", "the cat sat on the mat")
        score_full = bleu1("the cat sat on the mat", "the cat sat on the mat")
        assert score_short < score_full

    def test_empty_pred(self):
        assert bleu1("", "hello") == 0.0

    def test_empty_ref(self):
        assert bleu1("hello", "") == 0.0


class TestROUGE2:
    def test_exact_match(self):
        assert rouge2("the cat sat on mat", "the cat sat on mat") == 1.0

    def test_no_bigram_overlap(self):
        assert rouge2("hello world", "foo bar baz") == 0.0

    def test_partial_overlap(self):
        # pred bigrams: (the, cat), (cat, sat)
        # ref bigrams:  (the, cat), (cat, ran)
        # overlap: (the, cat) = 1
        r2 = rouge2("the cat sat", "the cat ran")
        assert 0 < r2 < 1

    def test_too_short(self):
        assert rouge2("one", "two") == 0.0


class TestROUGEL:
    def test_exact_match(self):
        assert rouge_l("the cat sat", "the cat sat") == 1.0

    def test_no_overlap(self):
        assert rouge_l("hello world", "foo bar") == 0.0

    def test_subsequence(self):
        # LCS of "the cat sat on mat" and "the cat on mat" is "the cat on mat" (4)
        # P = 4/5, R = 4/4 = 1.0
        rl = rouge_l("the cat sat on mat", "the cat on mat")
        assert rl > 0.8

    def test_both_empty(self):
        assert rouge_l("", "") == 1.0


class TestMETEOR:
    def test_exact_match(self):
        score = meteor("the cat sat on the mat", "the cat sat on the mat")
        # Exact match: all tokens match, 1 chunk → minimal penalty
        assert score > 0.95

    def test_no_overlap(self):
        assert meteor("hello world", "foo bar") == 0.0

    def test_reordered_penalized(self):
        # Same tokens but different order → more chunks → penalty
        score_ordered = meteor("alice likes coffee", "alice likes coffee")
        score_reversed = meteor("coffee likes alice", "alice likes coffee")
        assert score_ordered > score_reversed

    def test_both_empty(self):
        assert meteor("", "") == 1.0


class TestSBERTSimilarity:
    def _make_embed(self):
        """Mock embed: hash-based deterministic embeddings."""
        def embed(texts):
            result = []
            for t in texts:
                rng = np.random.RandomState(hash(t) % 2**31)
                result.append(rng.randn(64).astype(np.float32))
            return np.array(result)
        return embed

    def test_identical_texts(self):
        sim = sbert_similarity("hello world", "hello world", self._make_embed())
        assert sim == pytest.approx(1.0)

    def test_different_texts(self):
        sim = sbert_similarity("hello world", "foo bar baz", self._make_embed())
        assert sim < 1.0

    def test_empty_pred(self):
        assert sbert_similarity("", "hello", self._make_embed()) == 0.0

    def test_empty_ref(self):
        assert sbert_similarity("hello", "", self._make_embed()) == 0.0


class TestComputeAllMetrics:
    def test_returns_all_keys(self):
        result = compute_all_metrics("the cat sat", "the cat sat")
        assert set(result.keys()) == {"f1", "bleu1", "rouge_l", "rouge_2", "meteor"}

    def test_with_embed_fn(self):
        def embed(texts):
            return np.random.randn(len(texts), 64).astype(np.float32)

        result = compute_all_metrics("the cat sat", "the cat sat", embed_fn=embed)
        assert "sbert_sim" in result

    def test_exact_match_all_high(self):
        result = compute_all_metrics("alice works at google", "alice works at google")
        assert result["f1"] == pytest.approx(1.0)
        assert result["bleu1"] == pytest.approx(1.0)
        assert result["rouge_l"] == pytest.approx(1.0)
        assert result["rouge_2"] == pytest.approx(1.0)
        assert result["meteor"] > 0.9
