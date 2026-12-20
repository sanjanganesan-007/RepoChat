"""Stage 3: keyword search with BM25.

BM25 is the classic search-engine ranking formula. Roughly: a chunk scores
high if it contains the query's words, especially *rare* words (a match on
"scheduler" counts more than a match on "int"). It's fast, needs no model,
and is great at exact identifiers like `copyout` or `PTE_V`.

Later we'll add vector (embedding) search, which is better at meaning
("how does a process give up the CPU?" -> `yield`, `sched`). Combining the
two is the "hybrid" part of hybrid retrieval.

The one piece worth understanding is the tokenizer: code identifiers like
`allocproc` or `copy_out` need splitting so the words inside them can match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from repochat.chunker import Chunk

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

# Very common words that add noise. Kept short on purpose.
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "is", "it", "and", "or", "for", "on",
    "how", "what", "does", "do", "where", "which", "this", "that", "with", "be",
}


def tokenize(text: str) -> list[str]:
    """Split text/code into lowercase search terms.

    "copy_out(pagetable)" -> ["copy_out", "copy", "out", "pagetable"]
    "allocProc"           -> ["allocproc", "alloc", "proc"]
    We keep the whole identifier AND its parts, so both `copy_out` and
    "copy" match.
    """
    tokens: list[str] = []
    for word in _WORD_RE.findall(text):
        lower = word.lower()
        parts = [p.lower() for piece in word.split("_") for p in _CAMEL_RE.findall(piece)]
        tokens.append(lower)
        if len(parts) > 1:
            tokens.extend(parts)
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def _searchable_text(chunk: Chunk) -> str:
    """What BM25 actually indexes: the file path and name boost matches."""
    return f"{chunk.path} {chunk.name} {chunk.text}"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(_searchable_text(c)) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [SearchResult(self.chunks[i], float(scores[i])) for i in ranked[:k] if scores[i] > 0]
