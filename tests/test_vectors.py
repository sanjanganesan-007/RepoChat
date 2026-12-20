"""Tests for vector search. They use a tiny fake embedder, so no model
download is needed. The fake model only checks the plumbing (embedding,
caching, ranking); real quality is checked by hand with `repochat compare`.
"""

import numpy as np

from repochat.chunker import Chunk
from repochat.vectors import VectorIndex

VOCAB = ["ensemble", "variance", "plot", "figure", "data", "load"]


class FakeEmbedder:
    """Counts vocabulary words. Good enough to test ranking + cache."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def _vec(self, text):
        v = np.array([text.lower().count(w) for w in VOCAB], dtype=float) + 1e-3
        return v / np.linalg.norm(v)

    def embed_documents(self, texts):
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


CHUNKS = [
    Chunk("src/plotting.py", 1, 10, "function", "plot_bands", "draw the figure plot"),
    Chunk("src/nn_model.py", 1, 10, "function", "ensemble_predict", "ensemble variance mixture"),
    Chunk("src/data.py", 1, 10, "function", "load_data", "load the data"),
]


def test_vector_search_ranks_by_similarity(tmp_path):
    index = VectorIndex(CHUNKS, FakeEmbedder(), cache_dir=tmp_path)
    assert index.search("ensemble variance", k=1)[0].chunk.name == "ensemble_predict"
    assert index.search("make a figure", k=1)[0].chunk.name == "plot_bands"


def test_vectors_are_cached(tmp_path):
    emb = FakeEmbedder()
    VectorIndex(CHUNKS, emb, cache_dir=tmp_path)
    VectorIndex(CHUNKS, emb, cache_dir=tmp_path)
    assert emb.calls == 1  # second index loaded from disk


def test_cache_rebuilds_when_code_changes(tmp_path):
    emb = FakeEmbedder()
    VectorIndex(CHUNKS, emb, cache_dir=tmp_path)
    changed = CHUNKS[:2] + [Chunk("src/data.py", 1, 10, "function", "load_data", "new code")]
    VectorIndex(changed, emb, cache_dir=tmp_path)
    assert emb.calls == 2
