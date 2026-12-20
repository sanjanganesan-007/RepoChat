"""Command-line entry point, so each stage can be poked at on its own.

    python -m repochat stats   <repo>
    python -m repochat chunks  <repo> --file src/nn_model.py
    python -m repochat search  <repo> "question"                 # BM25 (keywords)
    python -m repochat search  <repo> "question" --mode vector   # embeddings
    python -m repochat compare <repo> "question"                 # both, side by side

<repo> is a local folder or a git URL.
"""

from __future__ import annotations

import argparse
from collections import Counter

from repochat.bm25 import BM25Index, SearchResult
from repochat.chunker import Chunk, chunk_files
from repochat.loader import load_files


def _load_chunks(repo: str) -> list[Chunk]:
    return chunk_files(load_files(repo))


def _vector_index(chunks: list[Chunk]):
    # Imported here so BM25-only commands don't load the embedding model.
    from repochat.vectors import FastEmbedder, VectorIndex

    return VectorIndex(chunks, FastEmbedder())


def _print_results(results: list[SearchResult], show: bool) -> None:
    for rank, r in enumerate(results, start=1):
        c = r.chunk
        print(f"\n#{rank}  {c.id}  {c.name or c.kind}  (score {r.score:.2f})")
        if show:
            print("    " + "\n    ".join(c.text.splitlines()[:15]))


def cmd_stats(args: argparse.Namespace) -> None:
    files = load_files(args.repo)
    chunks = chunk_files(files)
    print(f"{len(files)} files -> {len(chunks)} chunks")
    for kind, n in Counter(c.kind for c in chunks).most_common():
        print(f"  {kind:<9} {n}")


def cmd_chunks(args: argparse.Namespace) -> None:
    files = [f for f in load_files(args.repo) if f.path == args.file]
    if not files:
        raise SystemExit(f"File not found in repo: {args.file}")
    for c in chunk_files(files):
        print(f"{c.id:<28} {c.kind:<9} {c.name}")


def cmd_search(args: argparse.Namespace) -> None:
    chunks = _load_chunks(args.repo)
    index = BM25Index(chunks) if args.mode == "bm25" else _vector_index(chunks)
    _print_results(index.search(args.query, k=args.k), args.show)


def cmd_compare(args: argparse.Namespace) -> None:
    """Print BM25 and vector top-k next to each other to see where they differ."""
    chunks = _load_chunks(args.repo)
    bm25 = BM25Index(chunks).search(args.query, k=args.k)
    vec = _vector_index(chunks).search(args.query, k=args.k)
    width = 45
    print(f"\n{'BM25 (keywords)':<{width}} vector (meaning)")
    for i in range(args.k):
        left = _label(bm25[i].chunk) if i < len(bm25) else ""
        right = _label(vec[i].chunk) if i < len(vec) else ""
        print(f"{i + 1}. {left:<{width - 3}} {i + 1}. {right}")


def _label(c: Chunk) -> str:
    return f"{c.path}:{c.start_line} {c.name}".strip()


def main() -> None:
    p = argparse.ArgumentParser(prog="repochat")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("stats", help="count files and chunks")
    s.add_argument("repo")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("chunks", help="list the chunks of one file")
    s.add_argument("repo")
    s.add_argument("--file", required=True)
    s.set_defaults(func=cmd_chunks)

    s = sub.add_parser("search", help="search the repo")
    s.add_argument("repo")
    s.add_argument("query")
    s.add_argument("--mode", choices=["bm25", "vector"], default="bm25")
    s.add_argument("-k", type=int, default=5, help="number of results")
    s.add_argument("--show", action="store_true", help="print the start of each chunk")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("compare", help="BM25 vs vector results side by side")
    s.add_argument("repo")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(func=cmd_compare)

    args = p.parse_args()
    args.func(args)
