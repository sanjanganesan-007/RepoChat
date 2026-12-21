"""Stage 4: hybrid search = keyword (BM25) + meaning (vectors), merged.

Why merge? On our test questions each method wins some the other loses:
BM25 nails exact names and wording, vectors catch paraphrases. A merged
ranking keeps the best of both.

The problem: their scores aren't comparable. BM25 gives numbers like 6.97,
vector search gives cosine similarities like 0.78. Adding them would let
BM25 dominate just because its numbers are bigger.

The fix: ignore the scores and use only the *rank* (1st, 2nd, 3rd...).
This is Reciprocal Rank Fusion (RRF). Each method gives every chunk it found
points equal to:

        1 / (K + rank)          with K = 60 (the value from the original paper)

and a chunk's final score is the sum of its points from both methods.

Example with K = 60:
    chunk A: BM25 rank 1, vector rank 5   -> 1/61 + 1/65 = 0.0318
    chunk B: BM25 rank 9, not in vector   -> 1/69        = 0.0145
    chunk C: vector rank 1, BM25 rank 2   -> 1/61 + 1/62 = 0.0325  <- wins

So a chunk that BOTH methods like beats one that only one method loves.
K controls how much the top ranks dominate: a small K makes rank 1 worth
much more than rank 5; a big K flattens the difference.
"""

from __future__ import annotations

from repochat.bm25 import BM25Index, SearchResult
from repochat.chunker import Chunk

RRF_K = 60  # standard value; rarely worth tuning
CANDIDATES = 20  # how deep we look into each method's ranking


def reciprocal_rank_fusion(
    rankings: list[list[SearchResult]], k: int = RRF_K
) -> list[SearchResult]:
    """Merge several ranked lists into one, using only positions.

    Works for any number of rankings, so a third method (say, a file-name
    matcher) could be added later without changing this function.
    The returned `score` is the RRF score, not the original one.
    """
    fused: dict[str, float] = {}  # chunk id -> RRF score
    chunk_by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            cid = result.chunk.id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            chunk_by_id[cid] = result.chunk
    ordered = sorted(fused, key=fused.get, reverse=True)
    return [SearchResult(chunk_by_id[cid], fused[cid]) for cid in ordered]


class HybridIndex:
    """Runs both searches and fuses them. Same `.search()` as the others."""

    def __init__(self, bm25: BM25Index, vectors):
        # `vectors` is a VectorIndex. Not type-annotated so this module
        # doesn't import fastembed just to be imported.
        self.bm25 = bm25
        self.vectors = vectors

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        keyword_hits = self.bm25.search(query, k=CANDIDATES)
        meaning_hits = self.vectors.search(query, k=CANDIDATES)
        return reciprocal_rank_fusion([keyword_hits, meaning_hits])[:k]
