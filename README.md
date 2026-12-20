# RepoChat

Ask questions about a GitHub repository and get answers that cite the exact
files and lines they came from. Built as a small, readable RAG
(retrieval-augmented generation) system, and evaluated on the
[xv6](https://github.com/mit-pdos/xv6-riscv) teaching OS.

> Status: **Step 1 of 6 done** (load repo, chunk code, keyword search).

## How the pieces fit

```
 repo (folder or git URL)
        │
        ▼
 loader.py   find source files, skip junk           -> SourceFile(path, text)
        │
        ▼
 chunker.py  split on functions/classes (tree-sitter) -> Chunk(path, lines, name, text)
        │
        ├──────────────► bm25.py     keyword search   (done)
        └──────────────► vectors.py  meaning search   (step 2)
                              │
                              ▼
                    hybrid.py  merge both rankings    (step 3)
                              │
                              ▼
                    answer.py  Claude writes the answer
                               from the top chunks,
                               citing path:lines      (step 4)
                              │
                              ▼
                    app.py     Streamlit chat UI      (step 5)
                    eval/      questions about xv6 +
                               scores for retrieval   (step 6)
```

Each module does one job and has a docstring at the top explaining it.
Read them in pipeline order: `loader.py` → `chunker.py` → `bm25.py` → `cli.py`.

### Key ideas

- **Chunking on syntax, not line counts.** tree-sitter parses C and Python
  into a syntax tree. Each top-level function or class becomes one chunk,
  with the comment just above it. Code between functions (includes, globals,
  structs) becomes "glue" chunks. Chunks over 120 lines are split into
  overlapping windows. Other files (Makefile, assembly, README) are cut into
  60-line windows.
- **BM25 keyword search.** Scores chunks by how many rare query words they
  contain. Identifiers are split (`copy_out` → `copy`, `out`) so partial
  words match. It is great for exact names, weak at paraphrases. That gap is
  why step 2 adds embeddings.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/mit-pdos/xv6-riscv.git data/xv6-riscv
```

## Try it (step 1)

```bash
# How many files and chunks?
python -m repochat stats data/xv6-riscv
#   76 files -> 505 chunks (387 functions, 101 glue, 16 windows, 1 class)

# See how one file was split
python -m repochat chunks data/xv6-riscv --file kernel/proc.c

# Keyword search (add --show to print each chunk)
python -m repochat search data/xv6-riscv "how does the scheduler pick the next process to run"
#   #1  kernel/proc.c:421-470  scheduler

# A git URL works too (cloned into .repochat_cache/)
python -m repochat search https://github.com/mit-pdos/xv6-riscv "copyout"

# Tests (no network needed)
pytest -q
```

## Roadmap

| Step | What | New files |
|------|------|-----------|
| 1 ✅ | Load repo, tree-sitter chunking, BM25 search, CLI | `loader.py`, `chunker.py`, `bm25.py`, `cli.py` |
| 2 | Embed chunks, vector search, cache the index on disk | `vectors.py` |
| 3 | Hybrid retrieval: merge BM25 + vector ranks (reciprocal rank fusion) | `hybrid.py` |
| 4 | Answer with Claude from the top chunks, with `path:line` citations | `answer.py` |
| 5 | Streamlit chat UI with clickable sources | `app.py` |
| 6 | Eval on xv6: ~30 questions with known answer locations; report recall@k for BM25 vs vector vs hybrid | `eval/` |

## Known limitations / good first features

- **Exact-name lookups can lose to longer chunks.** Searching `copyout`
  ranks `either_copyout` above the real `copyout` in `kernel/vm.c`, because
  BM25 penalizes long chunks. A fix: boost chunks whose `name` equals a query
  token (try it in `bm25.py`, then add a test).
- Assembly (`.S`) files are chunked by lines, not by labels.
- Only C and Python are parsed. Adding a language is three lines in
  `chunker.py` (see the comment there).
