"""Command-line entry point, so each stage can be poked at on its own.

    python -m repochat stats  <repo>
    python -m repochat chunks <repo> --file kernel/proc.c
    python -m repochat search <repo> "how does the scheduler pick a process"

<repo> is a local folder or a git URL.
"""

from __future__ import annotations

import argparse
from collections import Counter

from repochat.bm25 import BM25Index
from repochat.chunker import chunk_files
from repochat.loader import load_files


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
    index = BM25Index(chunk_files(load_files(args.repo)))
    for rank, r in enumerate(index.search(args.query, k=args.k), start=1):
        c = r.chunk
        print(f"\n#{rank}  {c.id}  {c.name or c.kind}  (score {r.score:.2f})")
        if args.show:
            print("    " + "\n    ".join(c.text.splitlines()[:15]))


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

    s = sub.add_parser("search", help="BM25 keyword search")
    s.add_argument("repo")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5, help="number of results")
    s.add_argument("--show", action="store_true", help="print the start of each chunk")
    s.set_defaults(func=cmd_search)

    args = p.parse_args()
    args.func(args)
