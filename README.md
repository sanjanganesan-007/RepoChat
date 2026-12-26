# RepoChat: ask questions about any GitHub repository

**[Try it live](https://repochatsanjan.streamlit.app/)**: paste a public GitHub link and ask a question. It may take a minute to wake up if nobody has used it recently.

A small, readable RAG (retrieval-augmented generation) system for code. Give it a GitHub URL or a local folder, ask a question in plain English, and get an answer that cites the exact files and lines it came from.

![RepoChat explaining how a deep ensemble's variance is computed, citing src/nn_model.py:140-166](docs/images/answer.png)

*A Gemini answer in the web page, about my [predictive-uncertainty-regression](https://github.com/sanjanganesan-007/predictive-uncertainty-regression) repo.*

- **Splits code by function, not by line count**, using tree-sitter for Python and C. Every other text file is still indexed, in overlapping windows.
- **Hybrid search:** BM25 keyword ranking and local vector embeddings, merged with reciprocal rank fusion.
- **Checked citations:** the model may only cite the chunks it was given, and any citation outside them is flagged.
- **Free to run:** embeddings run on your CPU, and answers use Gemini's free tier by default (Claude is optional).

## Quick start

You need [Python 3.10+](https://www.python.org/downloads/), [Git](https://git-scm.com/downloads) (RepoChat uses it to download repositories) and a free [Gemini API key](https://aistudio.google.com/apikey).

**Windows (Command Prompt)**
```bat
git clone https://github.com/sanjanganesan-007/RepoChat.git
cd RepoChat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set GEMINI_API_KEY=your-key
streamlit run app.py
```

**macOS / Linux**
```bash
git clone https://github.com/sanjanganesan-007/RepoChat.git
cd RepoChat
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY=your-key
streamlit run app.py
```

Open http://localhost:8501, paste any public GitHub link into the sidebar and ask a question. The first run takes a few minutes because it downloads the libraries and a ~66 MB embedding model. Use public code only: Gemini's free tier may use what you send to improve Google's products.

For PowerShell, the command line or the optional steps, see [Setup](#setup) and [Usage](#usage).

## Results

Does search find the code that answers the question? Measured on 14 labelled questions about predictive-uncertainty-regression (18 files, 76 chunks), each marked with the function that answers it:

| Method | Right chunk ranked first | Right chunk in top 5 |
|---|---:|---:|
| BM25 (keywords) | 4 / 14 | 9 / 14 |
| Vector (meaning) | 8 / 14 | 10 / 14 |
| **Hybrid (RRF)** | **8 / 14** | **11 / 14** |

- Hybrid ties vector search for first place and finds the most answers in the top 5. The model reads the top 8 by default, so it gets a little more than this table measures.
- All three methods miss the same three questions, for example "what loss function trains the neural network", which should find `gaussian_nll`.
- This is a small test on one repository, and it scores retrieval only. The correctness of the written answers has not been measured.

Reproduce it with `python -m eval.retrieval_eval data/pur` after the [setup](#setup) below.

## How it works

```mermaid
flowchart TD
    A[GitHub URL or local folder] --> B["loader.py<br/>find text files, skip binaries, data and libraries"]
    B --> C["chunker.py<br/>split into functions and classes"]
    C --> D["bm25.py<br/>keyword search"]
    C --> E["vectors.py<br/>meaning search"]
    D --> F["hybrid.py<br/>merge the two rankings"]
    E --> F
    F -->|top 8 chunks| G["answer.py + llm.py<br/>write the answer, check citations"]
    G --> H["app.py (web page) or cli.py (terminal)"]
```

- **Skipping code the project didn't write.** Folders of copied-in libraries
  and build output (`node_modules`, `vendor`, `third_party`, STM32's `CMSIS`,
  `*_HAL_Driver`, `Middlewares` and `Debug`, ...) are left out, because a big
  library can drown out the project's own code in search. The web page and the
  `stats` command list what was skipped. The names are in `loader.py`.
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
  one method loves. This is the default for `search`.
- **Answers from an LLM.** `answer.py` sends the top 8 hybrid chunks to a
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

## Setup

The same steps in more detail, with the optional ones.

**Git and Python 3.10 or newer are required** (tree-sitter 0.25 doesn't install on
older versions). Check with `python --version`. Tested on 3.13.

**1. Get the code, create a virtual environment and install the packages**

```bash
git clone https://github.com/sanjanganesan-007/RepoChat.git
cd RepoChat
```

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

## Usage

### Web page

```bash
streamlit run app.py
```

Open http://localhost:8501 and paste a GitHub URL or a local folder into the sidebar. Each answer has a **Sources** panel with the exact code the model was given and which chunks it cited. Set `GEMINI_API_KEY` in the same terminal first (setup step 4).

### Put it online

The [live site](https://repochatsanjan.streamlit.app/) runs on [Streamlit Community Cloud](https://share.streamlit.io) (free). To host your own copy, create an app from your fork with `app.py` as the main file, and paste this into **Advanced settings → Secrets**:

```toml
GEMINI_API_KEY = "your-key"
REPOCHAT_HOSTED = "1"
```

`REPOCHAT_HOSTED` turns on the rules a public site needs, all in `repochat/hosted.py`: only public GitHub links (never folders on the server), a limit on repository size, and a limit on questions so visitors can't use up the free Gemini quota. Visitors can add their own Gemini key to go past the question limit. Never put a key in a file in the repository.

### Command line

```bash
# Ask a question (needs the Gemini key); --dry-run prints the prompt without calling the API
python -m repochat ask data/pur "how are the synthetic training and test points sampled"
python -m repochat ask data/pur "how are the synthetic training and test points sampled" --dry-run

# Search only, no API key needed; --mode is hybrid (default), bm25 or vector
python -m repochat search data/pur "interval coverage metric" --mode vector
python -m repochat compare data/pur "how do I reproduce all the figures"

# See how a repo is split up
python -m repochat stats data/pur
python -m repochat chunks data/pur --file src/nn_model.py

# Any public git URL works in place of a folder
python -m repochat stats https://github.com/expressjs/express
```

When an answer is wrong, look at its sources first. If the right code isn't there, search missed it; if it is there, the prompt or the model is at fault.

### Tests

```bash
pip install -r requirements.txt
pytest -q                             # no network or API key needed
```

## Repository layout

```
app.py                  Streamlit web page
repochat/
  loader.py             find source files in a folder or git URL
  chunker.py            tree-sitter chunks for Python and C, line windows for the rest
  bm25.py               keyword search
  vectors.py            local embeddings, cached on disk
  hybrid.py             reciprocal rank fusion
  answer.py             prompt, answer and citation check
  llm.py                Gemini and Claude providers
  hosted.py             safety rules for the public website
  cli.py                command-line interface
eval/                   labelled questions and the retrieval score script
tests/                  pytest suite
```

Each module does one job and starts with a docstring explaining it. To read the code, follow the order above from `loader.py` to `cli.py`.

## Limitations

- Library folders are recognised by name, so an unusual name can slip through, and code inside a skipped folder can't be asked about.
- Only Python and C are split by function. Other languages use 60-line windows, so their citations are less precise. Adding one takes a few lines in `chunker.py` plus its tree-sitter package.
- Markdown and LaTeX are split by lines, not by section, so long documents can crowd code out of the results.
- BM25 penalises long chunks, so searching for an exact function name can rank a shorter chunk first.
- Each question is answered on its own; the model does not see earlier questions in the chat.
