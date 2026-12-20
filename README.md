# RepoChat

Ask questions about a GitHub repository and get answers that cite the exact
files and lines they came from. Built as a small, readable RAG
(retrieval-augmented generation) system, and evaluated on my own
[predictive-uncertainty-regression](https://github.com/sanjanganesan-007/predictive-uncertainty-regression)
project (Python code, README and a LaTeX report).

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
                    eval/      questions about the
                               target repo +
                               scores for retrieval   (step 6)
```

Each module does one job and has a docstring at the top explaining it.
Read them in pipeline order: `loader.py` → `chunker.py` → `bm25.py` → `cli.py`.

### Key ideas

- **Chunking on syntax, not line counts.** tree-sitter parses C and Python
  into a syntax tree. Each top-level function or class becomes one chunk,
  with the comment just above it. Code between functions (includes, globals,
  structs) becomes "glue" chunks. Chunks over 120 lines are split into
  overlapping windows. Other files (Markdown, LaTeX, Makefile, ...) are cut
  into 60-line windows.
- **BM25 keyword search.** Scores chunks by how many rare query words they
  contain. Identifiers are split (`copy_out` → `copy`, `out`) so partial
  words match. It is great for exact names, weak at paraphrases. That gap is
  why step 2 adds embeddings.

## Works on any repo

RepoChat is not tied to one project. Point it at **any local folder or any
public git URL** and it will index it. The predictive-uncertainty-regression
repo is only the demo and the evaluation set.

```bash
python -m repochat stats  https://github.com/expressjs/express
python -m repochat search /path/to/any/checkout "where is the config loaded"
```

What happens per language:

| Files | How they are chunked |
|---|---|
| C, Python (`.c .h .py`) | One chunk per function/class, via tree-sitter |
| Any other text file (JS, Java, Go, Markdown, LaTeX, YAML, ...) | 60-line overlapping windows |
| Binaries, images, CSV/JSON data, lock files, `node_modules/` | Skipped |

Tested on a JavaScript repo (expressjs/express): 215 files, 649 window
chunks, search works. Adding tree-sitter for another language is a few
lines in `chunker.py` and makes its chunks function-shaped.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/sanjanganesan-007/predictive-uncertainty-regression.git data/pur
```

## Try it (step 1)

```bash
# How many files and chunks?
python -m repochat stats data/pur
#   17 files -> 75 chunks (35 functions, 8 classes, 13 glue, 19 windows)

# See how one file was split
python -m repochat chunks data/pur --file src/nn_model.py

# Keyword search (add --show to print each chunk)
python -m repochat search data/pur "evidence maximisation for alpha and beta"
#   #1  src/linear_models.py:99-168  BayesianLinearRegression

# A git URL works too (cloned into .repochat_cache/)
python -m repochat search https://github.com/sanjanganesan-007/predictive-uncertainty-regression "softplus variance"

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
| 6 | Eval on predictive-uncertainty-regression: ~30 questions with known answer locations; report recall@k for BM25 vs vector vs hybrid | `eval/` |

## Known limitations / good first features

- **Paraphrased questions miss.** "how is the deep ensemble predictive
  variance computed" ranks `src/metrics.py` glue first, because the code
  never uses those exact words together. Vector search (step 2) is the fix.
- **Exact-name lookups can lose to longer chunks**, because BM25 penalizes
  long chunks. Good first feature: boost chunks whose `name` equals a query
  token (try it in `bm25.py`, then add a test).
- Markdown and LaTeX are chunked by lines, not by headings/sections.
- Only C and Python are split by function; other languages use line
  windows. Adding JS/TS/Java/Go is a few lines in `chunker.py` (see the
  comment there) plus `pip install tree-sitter-<lang>`.
