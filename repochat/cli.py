"""Command-line entry point, so each stage can be poked at on its own.

    python -m repochat stats   <repo>
    python -m repochat chunks  <repo> --file src/nn_model.py
    python -m repochat search  <repo> "question"                 # hybrid (default)
    python -m repochat search  <repo> "question" --mode bm25     # keywords only
    python -m repochat search  <repo> "question" --mode vector   # meaning only
    python -m repochat compare <repo> "question"                 # all three, side by side
    python -m repochat ask     <repo> "question"                 # Gemini answers, with citations
    python -m repochat ask     <repo> "question" --provider claude

<repo> is a local folder or a git URL.
"""

from __future__ import annotations

import argparse
from collections import Counter

from repochat.answer import TOP_K
from repochat.bm25 import BM25Index, SearchResult
from repochat.chunker import Chunk, chunk_files
from repochat.hybrid import HybridIndex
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
    skipped: list[str] = []
    files = load_files(args.repo, skipped)
    chunks = chunk_files(files)
    print(f"{len(files)} files -> {len(chunks)} chunks")
    for kind, n in Counter(c.kind for c in chunks).most_common():
        print(f"  {kind:<9} {n}")
    if skipped:
        print("skipped library and build folders:")
        for folder in skipped:
            print(f"  {folder}")


def cmd_chunks(args: argparse.Namespace) -> None:
    files = [f for f in load_files(args.repo) if f.path == args.file]
    if not files:
        raise SystemExit(f"File not found in repo: {args.file}")
    for c in chunk_files(files):
        print(f"{c.id:<28} {c.kind:<9} {c.name}")


def cmd_search(args: argparse.Namespace) -> None:
    chunks = _load_chunks(args.repo)
    if args.mode == "bm25":
        index = BM25Index(chunks)
    elif args.mode == "vector":
        index = _vector_index(chunks)
    else:
        index = HybridIndex(BM25Index(chunks), _vector_index(chunks))
    _print_results(index.search(args.query, k=args.k), args.show)


def cmd_compare(args: argparse.Namespace) -> None:
    """Print BM25, vector and hybrid top-k in columns to see where they differ."""
    chunks = _load_chunks(args.repo)
    bm25, vectors = BM25Index(chunks), _vector_index(chunks)
    columns = {
        "BM25 (keywords)": bm25.search(args.query, k=args.k),
        "vector (meaning)": vectors.search(args.query, k=args.k),
        "hybrid (RRF)": HybridIndex(bm25, vectors).search(args.query, k=args.k),
    }
    width = 38
    print()
    print("".join(f"{title:<{width}}" for title in columns))
    for i in range(args.k):
        cells = [_label(r[i].chunk) if i < len(r) else "" for r in columns.values()]
        print("".join(f"{i + 1}. {cell[: width - 4]:<{width - 3}}" for cell in cells))


def cmd_ask(args: argparse.Namespace) -> None:
    """Hybrid search for the top chunks, then a language model answers from them."""
    from repochat.answer import SYSTEM_PROMPT, answer_question, build_user_message

    chunks = _load_chunks(args.repo)
    index = HybridIndex(BM25Index(chunks), _vector_index(chunks))
    if args.dry_run:
        # Show exactly what the model would be sent, without calling it.
        print(SYSTEM_PROMPT + "\n\n" + "=" * 60 + "\n")
        print(build_user_message(args.query, index.search(args.query, k=args.k)))
        return
    from repochat.llm import LLMError

    print(f"Asking {args.provider}... (this can take up to a minute)", flush=True)
    try:
        result = answer_question(args.query, index, provider=args.provider, k=args.k)
    except LLMError as e:
        raise SystemExit(f"\n{e}")
    except KeyboardInterrupt:  # Ctrl+C while waiting: exit quietly
        raise SystemExit("\nStopped.")

    print("\n" + result.text)
    print(f"\nSources {args.provider} was given (* = cited in the answer):")
    for r in result.sources:
        mark = "*" if r.chunk.id in result.cited else " "
        print(f"  {mark} {r.chunk.id}  {r.chunk.name}")
    if result.invented:
        print("\nWarning: cited sources that were never sent:", ", ".join(result.invented))


def _label(c: Chunk) -> str:
    """Short label for a column: file name, start line, function name."""
    return f"{c.path.split('/')[-1]}:{c.start_line} {c.name}".strip()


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
    s.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    s.add_argument("-k", type=int, default=5, help="number of results")
    s.add_argument("--show", action="store_true", help="print the start of each chunk")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("compare", help="BM25, vector and hybrid results side by side")
    s.add_argument("repo")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("ask", help="answer a question with an LLM, citing the code")
    s.add_argument("repo")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=TOP_K, help="number of chunks the model reads")
    s.add_argument("--provider", choices=["gemini", "claude"], default="gemini",
                   help="gemini (free tier, default) or claude (paid)")
    s.add_argument("--dry-run", action="store_true", help="print the prompt, don't call the model")
    s.set_defaults(func=cmd_ask)

    args = p.parse_args()
    args.func(args)
