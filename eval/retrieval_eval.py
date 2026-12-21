"""Score the three search methods on hand-written questions.

    python -m eval.retrieval_eval <repo> [eval/questions.json]

Each question names the file (and function/class) that answers it.
We count a hit when that chunk shows up in a method's top k:
  hit@1 = it was the first result
  hit@5 = it was somewhere in the first five
For questions with "name": "" (module-level code), any chunk in that file
with no name counts. "name" can also be a list of acceptable answers.

This is the seed of step 6's evaluation; the question set will grow.
"""

from __future__ import annotations

import json
import sys

from repochat.bm25 import BM25Index
from repochat.chunker import Chunk, chunk_files
from repochat.hybrid import HybridIndex
from repochat.loader import load_files
from repochat.vectors import FastEmbedder, VectorIndex


def is_answer(chunk: Chunk, item: dict) -> bool:
    # "name" may be a list when several chunks fully answer the question.
    names = item["name"] if isinstance(item["name"], list) else [item["name"]]
    return chunk.path == item["path"] and chunk.name in names


def main() -> None:
    repo = sys.argv[1]
    questions_file = sys.argv[2] if len(sys.argv) > 2 else "eval/questions.json"
    items = json.load(open(questions_file))

    chunks = chunk_files(load_files(repo))
    bm25 = BM25Index(chunks)
    vectors = VectorIndex(chunks, FastEmbedder())
    methods = {"bm25": bm25, "vector": vectors, "hybrid": HybridIndex(bm25, vectors)}

    totals = {m: {"hit@1": 0, "hit@5": 0} for m in methods}
    print(f"{'question':<60} " + " ".join(f"{m:>7}" for m in methods))
    for item in items:
        row = []
        for m, index in methods.items():
            results = index.search(item["q"], k=5)
            ranks = [i + 1 for i, r in enumerate(results) if is_answer(r.chunk, item)]
            rank = ranks[0] if ranks else None
            totals[m]["hit@1"] += rank == 1
            totals[m]["hit@5"] += rank is not None
            row.append(f"{rank if rank else '-':>7}")
        print(f"{item['q'][:58]:<60} " + " ".join(row))

    n = len(items)
    print(f"\n{'rank of the right chunk (- = not in top 5)':<60}")
    for metric in ("hit@1", "hit@5"):
        print(f"{metric:<60} " + " ".join(f"{totals[m][metric]:>4}/{n:<2}" for m in methods))


if __name__ == "__main__":
    main()
