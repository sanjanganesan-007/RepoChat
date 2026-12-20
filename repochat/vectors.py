"""Stage 3b: meaning search with embeddings ("vector search").

BM25 matches words. Vector search matches *meaning*:
  1. An embedding model turns each chunk into a list of numbers (a vector,
     384 numbers for the default model). Chunks about similar things end up
     with similar vectors, even if they use different words.
  2. At question time we embed the question the same way.
  3. The best chunks are the ones whose vectors point in the most similar
     direction to the question's (cosine similarity = dot product of
     normalized vectors).

Embedding every chunk is the slow part, so the vectors are cached on disk.
The cache key is a hash of the model name + every chunk's text, so changing
the code in the repo (or the chunker) automatically rebuilds it.

The model runs locally via `fastembed` (ONNX, CPU only, no API key). The
first run downloads it (~130 MB) from Hugging Face.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from repochat.bm25 import SearchResult
from repochat.chunker import Chunk

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"  # small, fast, good at English + code
VECTOR_CACHE_DIR = Path(".repochat_cache") / "vectors"


class Embedder(Protocol):
    """Anything that turns text into vectors. Lets tests swap in a fake model."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """Local embedding model. Imported lazily so BM25-only use stays fast."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding

        self.name = model_name
        self._model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self._model.embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        # Some models (like bge) embed questions slightly differently from
        # documents; query_embed handles that for us.
        return _normalize(np.array(list(self._model.query_embed(text))))[0]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so a dot product = cosine similarity."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _embedding_text(chunk: Chunk) -> str:
    """What gets embedded: a small header gives the model context."""
    header = f"File: {chunk.path}"
    if chunk.name:
        header += f"\n{chunk.kind.capitalize()}: {chunk.name}"
    return f"{header}\n\n{chunk.text}"


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, cache_dir: Path = VECTOR_CACHE_DIR):
        self.chunks = chunks
        self.embedder = embedder
        texts = [_embedding_text(c) for c in chunks]

        # Cache: same model + same chunk texts -> reuse the saved vectors.
        key = hashlib.sha256("\x00".join([embedder.name, *texts]).encode()).hexdigest()[:16]
        cache_file = Path(cache_dir) / f"{key}.npy"
        if cache_file.exists():
            self.vectors = np.load(cache_file)
        else:
            print(f"Embedding {len(texts)} chunks with {embedder.name} (cached after this)...")
            self.vectors = embedder.embed_documents(texts)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, self.vectors)

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        q = self.embedder.embed_query(query)
        scores = self.vectors @ q  # one cosine similarity per chunk
        top = np.argsort(-scores)[:k]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in top]
