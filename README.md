# RepoChat

Ask questions about a GitHub repository and get answers that cite the exact
files and lines they came from. Built as a small, readable RAG
(retrieval-augmented generation) system, and evaluated on my own
[predictive-uncertainty-regression](https://github.com/sanjanganesan-007/predictive-uncertainty-regression)
project (Python code, README and a LaTeX report).

> Status: **Step 5 of 6 done** (hybrid search, LLM answers with `path:line` citations, free via Gemini, and a web page).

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
        └──────────────► vectors.py  meaning search   (done)
                              │
                              ▼
                    hybrid.py  merge both rankings    (done)
                              │
                              ▼
                    answer.py  an LLM writes the answer
                               from the top chunks,
                               citing path:lines      (done)
                              │
                              ▼
                    app.py     Streamlit chat UI      (done)
                    eval/      questions about the
                               target repo +
                               scores for retrieval   (step 6)
```

Each module does one job and has a docstring at the top explaining it.
Read them in pipeline order: `loader.py` → `chunker.py` → `bm25.py` → `vectors.py` → `hybrid.py` → `answer.py` → `llm.py` → `cli.py`.

### Key ideas

- **Chunking on syntax, not line counts.** tree-sitter parses C and Python
  into a syntax tree. Each top-level function or class becomes one chunk,
  with the comment just above it. Code between functions (includes, globals,
  structs) becomes "glue" chunks. Chunks over 120 lines are split into
  overlapping windows. Other files (Markdown, LaTeX, Makefile, ...) are cut
  into 60-line windows.
- **BM25 keyword search.** Scores chunks by how many rare query words they
  contain. Identifiers are split (`copy_out` → `copy`, `out`) so partial
  words match. It is great for exact names, weak at paraphrases.
- **Vector search.** A small local embedding model (`BAAI/bge-small-en-v1.5`
  via `fastembed`, CPU only, no API key) turns every chunk into 384 numbers.
  The question is embedded the same way, and the chunks pointing in the most
  similar direction win. Vectors are cached in `.repochat_cache/vectors/`,
  keyed by a hash of the model + chunk texts, so editing the repo rebuilds
  them automatically. The first run downloads the model (~66 MB).
- **Hybrid search (Reciprocal Rank Fusion).** BM25 scores (like 6.97) and
  cosine similarities (like 0.78) can't be added, so we use only each
  chunk's *rank*. Each method gives a chunk `1 / (60 + rank)` points; the
  final score is the sum. A chunk both methods rank well beats one that only
  one method loves. This is now the default for `search`.
- **Answers from an LLM.** `answer.py` sends the top 5 hybrid chunks to a
  language model, each wrapped in `<source id="path:start-end">`, with
  instructions to use only those sources and cite their ids. The model never
  sees the rest of the repo. The answer's citations are then checked: any id
  it cites that wasn't sent is flagged as invented.
- **Pluggable providers.** `llm.py` holds one small function per provider,
  all with the same shape `ask(system, user) -> text`. **Gemini** is the
  default because it has a free tier; it is called over plain HTTPS with
  Python's built-in `urllib`, so it adds no dependency. **Claude**
  (`--provider claude`, `claude-opus-5-6`) is paid and needs
  `pip install anthropic`. Adding another provider is one function.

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

**Python 3.10 or newer is required** (tree-sitter 0.25 doesn't install on
older versions). Check with `python --version`. Tested on 3.13.

**1. Create a virtual environment and install the packages**

macOS / Linux:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (Command Prompt):
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
(In PowerShell, activate with `.venv\Scripts\Activate.ps1` instead.)

**2. Get the demo repo**
```bash
git clone --depth 1 https://github.com/sanjanganesan-007/predictive-uncertainty-regression.git data/pur
```

**3. (Recommended) Keep the embedding model in a permanent folder**

By default `fastembed` saves the model in the system temp folder, which
Windows (and some Linux setups) clean out, forcing a re-download. Point it at
a folder of your own before running RepoChat:

| Shell | Command |
|---|---|
| macOS / Linux | `export FASTEMBED_CACHE_PATH=~/.cache/fastembed` |
| Windows cmd | `set FASTEMBED_CACHE_PATH=%USERPROFILE%\.cache\fastembed` |
| PowerShell | `$env:FASTEMBED_CACHE_PATH = "$HOME\.cache\fastembed"` |

**4. (Only for `ask`) Get a free Gemini key**

Create one at [Google AI Studio](https://aistudio.google.com/apikey) (leave
billing off so you can't be charged), then set it in your terminal:

| Shell | Command |
|---|---|
| macOS / Linux | `export GEMINI_API_KEY=your-key` |
| Windows cmd | `set GEMINI_API_KEY=your-key` |
| PowerShell | `$env:GEMINI_API_KEY = "your-key"` |

The free tier may use what you send to improve Google's products, so only
use it on public code. Google renames Flash models often: if `ask` says the
model wasn't found, pick a current Flash model in AI Studio and set
`REPOCHAT_GEMINI_MODEL` to its name the same way.

<details><summary>Using Claude instead (paid)</summary>

```bash
pip install anthropic
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m repochat ask data/pur "question" --provider claude
```
</details>

`set`, `$env:` and `export` only last for that terminal window.

**First run is slow; later runs are fast.** `pip install` downloads the
libraries, and the first vector or hybrid search downloads the ~66 MB
embedding model and embeds every chunk. Both are reused afterwards (vectors
are cached in `.repochat_cache/`), so on a weak connection give the first run
a few minutes.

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

## Try it (steps 2 and 3)

```bash
python -m repochat search  data/pur "how is the deep ensemble predictive variance computed"   # hybrid
python -m repochat search  data/pur "interval coverage metric" --mode vector                 # or bm25
python -m repochat compare data/pur "how do I reproduce all the figures"                     # all three
```

## Try it (step 4)

```bash
python -m repochat ask data/pur "how are the synthetic training and test points sampled"
# -> Gemini's answer with [src/data.py:53-66]-style citations,
#    then the 5 sources it was given (* = cited)

python -m repochat ask data/pur "..." --provider claude   # paid alternative

python -m repochat ask data/pur "..." --dry-run   # print the exact prompt, no API call
```

When an answer is wrong, look at the sources list first. If the right code
isn't there, retrieval missed it (steps 1-3). If it is there, the prompt or
the model is at fault (`answer.py`).

## Try it (step 5): the web page

The page is optional and needs one more package, Streamlit (about 63 MB to
download on Windows on top of the main requirements, mostly `pyarrow` and
`pandas`):

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

Then open http://localhost:8501 and paste a GitHub URL (cloned on first use,
then cached) or a local folder into the sidebar's repo box, for example
`https://github.com/sanjanganesan-007/predictive-uncertainty-regression`.
Changing the repo starts a fresh chat. The sidebar also has the model (Gemini or Claude) and how many chunks it reads. Each answer
has a **Sources** panel showing the exact code the model was given, with the
cited chunks marked. Set `GEMINI_API_KEY` in the same terminal before
`streamlit run`, as in Setup step 4.

`app.py` has no search or AI logic of its own: it calls the same functions as
`cli.py`. The index is built once per repo (`@st.cache_resource`) because
Streamlit reruns the whole script on every click.

## How well does it find the right code?

`eval/questions.json` holds 14 hand-written questions about the
predictive-uncertainty-regression repo, each labelled with the function that
answers it. `python -m eval.retrieval_eval data/pur` checks where that
function lands in each method's top 5:

| Method | Right chunk at #1 | Right chunk in top 5 |
|---|---|---|
| BM25 (keywords) | 4 / 14 | 9 / 14 |
| Vector (meaning) | 8 / 14 | 10 / 14 |
| **Hybrid (RRF)** | **8 / 14** | **11 / 14** |

Hybrid ties vector on #1 and finds the most answers in the top 5, which is
what matters once the model reads the top 5 (step 4). Three questions are missed
by every method (e.g. "what loss function trains the neural network" should
find `gaussian_nll`), a good target for better chunk text later.

## Roadmap

| Step | What | New files |
|------|------|-----------|
| 1 ✅ | Load repo, tree-sitter chunking, BM25 search, CLI | `loader.py`, `chunker.py`, `bm25.py`, `cli.py` |
| 2 ✅ | Embed chunks, vector search, cache the vectors on disk | `vectors.py` |
| 3 ✅ | Hybrid retrieval: merge BM25 + vector ranks (reciprocal rank fusion), first eval | `hybrid.py`, `eval/` |
| 4 ✅ | LLM answers from the top chunks, with checked `path:line` citations; Gemini (free) or Claude | `answer.py`, `llm.py` |
| 5 ✅ | Streamlit chat page with a sources panel | `app.py`, `requirements-app.txt` |
| 6 | Eval on predictive-uncertainty-regression: ~30 questions with known answer locations; report recall@k for BM25 vs vector vs hybrid | `eval/` |

## Known limitations / good first features

- **Exact-name lookups can lose to longer chunks**, because BM25 penalizes
  long chunks. Good first feature: boost chunks whose `name` equals a query
  token (try it in `bm25.py`, then add a test).
- Markdown and LaTeX are chunked by lines, not by headings/sections.
- Only C and Python are split by function; other languages use line
  windows. Adding JS/TS/Java/Go is a few lines in `chunker.py` (see the
  comment there) plus `pip install tree-sitter-<lang>`.
