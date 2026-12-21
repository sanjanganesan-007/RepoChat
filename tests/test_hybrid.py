"""Tests for reciprocal rank fusion. Pure arithmetic, no models needed."""

from repochat.bm25 import SearchResult
from repochat.chunker import Chunk
from repochat.hybrid import reciprocal_rank_fusion


def _chunk(name):
    return Chunk(f"{name}.py", 1, 2, "function", name, "")


def _ranking(*names):
    # Scores are deliberately on different scales: RRF must ignore them.
    return [SearchResult(_chunk(n), 100.0 - i) for i, n in enumerate(names)]


def test_chunk_liked_by_both_methods_wins():
    keyword = _ranking("a", "c", "b")
    meaning = _ranking("c", "d", "a")
    fused = reciprocal_rank_fusion([keyword, meaning])
    # c is #2 and #1; a is #1 and #3 -> c edges out a.
    assert [r.chunk.name for r in fused[:2]] == ["c", "a"]


def test_scores_match_the_formula():
    fused = reciprocal_rank_fusion([_ranking("a"), _ranking("b", "a")], k=60)
    score = {r.chunk.name: r.score for r in fused}
    assert abs(score["a"] - (1 / 61 + 1 / 62)) < 1e-12
    assert abs(score["b"] - 1 / 61) < 1e-12


def test_chunk_found_by_one_method_is_kept():
    fused = reciprocal_rank_fusion([_ranking("a"), _ranking("b")])
    assert {r.chunk.name for r in fused} == {"a", "b"}
