"""RepoChat web page (step 5), built with Streamlit.

Run it with:
    streamlit run app.py
then open http://localhost:8501 in a browser.

This file has no search or AI logic of its own. It is a second front door
to the same functions cli.py uses:
    load_files -> chunk_files -> BM25Index + VectorIndex -> HybridIndex
    -> answer_question (which calls Gemini or Claude, see repochat/llm.py)

How Streamlit works, in one paragraph: every time you click or type, the
WHOLE script runs again from top to bottom. That is why:
  - the search index is built inside a function marked @st.cache_resource,
    so it is built once per repo and reused on every rerun;
  - the chat history lives in st.session_state, a dict that survives reruns.

The same file runs on your PC and on the public website. On the website
HOSTED is True, which adds the limits explained in repochat/hosted.py.
"""

from __future__ import annotations

import threading
from functools import partial

import streamlit as st

from repochat import hosted
from repochat.answer import TOP_K, answer_question
from repochat.bm25 import BM25Index
from repochat.chunker import chunk_files
from repochat.hybrid import HybridIndex
from repochat.llm import PROVIDERS, LLMError
from repochat.loader import load_files
from repochat.vectors import FastEmbedder, VectorIndex

# Map file extensions to code-highlighting languages for the sources panel.
_LANGUAGE = {".py": "python", ".c": "c", ".h": "c", ".md": "markdown", ".tex": "latex",
             ".js": "javascript", ".ts": "typescript", ".java": "java", ".go": "go"}

st.set_page_config(page_title="RepoChat", page_icon="💬", layout="wide")

HOSTED = hosted.is_hosted()


@st.cache_resource(show_spinner=False)
def get_embedder() -> FastEmbedder:
    """The embedding model (about 250 MB of memory), shared by every repo."""
    return FastEmbedder()


@st.cache_resource
def get_daily_limit() -> hosted.DailyLimit:
    """One counter for the whole site, not one per visitor."""
    return hosted.DailyLimit()


@st.cache_resource
def get_indexing_lock() -> threading.Lock:
    """Lets one visitor index at a time, so several can't fill the memory together."""
    return threading.Lock()


# On the website, keep only the last few repos in memory. On a PC, keep them all.
@st.cache_resource(
    show_spinner=False,
    max_entries=hosted.KEEP_REPOS if HOSTED else None,
    ttl=hosted.KEEP_SECONDS if HOSTED else None,
)
def build_index(repo: str) -> tuple[HybridIndex, int, int, list[str]]:
    """Load, chunk and index a repo once.

    Returns (index, n_files, n_chunks, skipped_folders).
    """
    if HOSTED:
        with get_indexing_lock():
            chunks, n_files, skipped = hosted.load_github_chunks(repo)
            index = HybridIndex(BM25Index(chunks), VectorIndex(chunks, get_embedder()))
        return index, n_files, len(chunks), skipped

    skipped: list[str] = []
    files = load_files(repo, skipped)
    chunks = chunk_files(files)
    index = HybridIndex(BM25Index(chunks), VectorIndex(chunks, get_embedder()))
    return index, len(files), len(chunks), skipped


def show_answer(entry: dict) -> None:
    """Draw one assistant reply: the answer, any warning, and its sources."""
    st.markdown(entry["text"])
    if entry["invented"]:
        st.warning("Cited lines that were never sent to the model: " + ", ".join(entry["invented"]))
    with st.expander(f"Sources ({len(entry['sources'])} chunks the model read)"):
        for src in entry["sources"]:
            mark = "✅ cited" if src["id"] in entry["cited"] else "not cited"
            st.markdown(f"**`{src['id']}`** {src['name']} · {mark}")
            ext = "." + src["id"].split(":")[0].rsplit(".", 1)[-1]
            st.code(src["text"], language=_LANGUAGE.get(ext, "text"))


# --- Sidebar: which repo, which model --------------------------------------
with st.sidebar:
    st.header("Settings")
    repo = st.text_input(
        "Public GitHub link" if HOSTED else "Repository (local folder or GitHub URL)",
        value="",  # starts empty: the user picks the repo
        placeholder="https://github.com/owner/repo",
        help=None if HOSTED else
        "A GitHub URL (cloned once, then cached) or a folder on this PC, e.g. C:\\code\\myrepo",
    ).strip()
    own_key = ""
    if HOSTED:
        provider = "gemini"
        own_key = st.text_input(
            "Your own Gemini key (optional)",
            type="password",
            help="Removes the question limit. Used only to call Gemini, never saved. "
            "Free from https://aistudio.google.com/apikey",
        ).strip()
    else:
        provider = st.selectbox(
            "Model", list(PROVIDERS), help="gemini has a free tier; claude is paid"
        )
    k = st.slider("Chunks the model reads", min_value=3, max_value=10, value=TOP_K)
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("RepoChat")
st.caption("Ask questions about a code repository. Answers cite the exact files and lines.")

# --- No repo yet: ask for one and stop ---------------------------------------
# Without this, build_index("") would index the current folder (RepoChat itself).
if not repo:
    if HOSTED:
        st.info("Paste a public GitHub link in the sidebar to start.")
        st.caption("Questions and code are sent to Google's Gemini, so use public code only.")
    else:
        st.info("Enter a GitHub URL or a local folder in the sidebar to start.")
    st.stop()

if HOSTED:
    try:
        repo = hosted.clean_github_url(repo)
    except hosted.HostedError as e:
        st.error(str(e))
        st.stop()

# A new repo means the old answers no longer apply, so start a fresh chat.
if st.session_state.get("repo") != repo:
    st.session_state.repo = repo
    st.session_state.messages = []

# --- Build (or reuse) the index for this repo ------------------------------
try:
    with st.spinner(f"Indexing {repo} (the first time takes a while)..."):
        index, n_files, n_chunks, skipped = build_index(repo)
except Exception as e:  # bad path, clone failure, ...: show it, don't crash
    st.error(f"Couldn't load the repository: {e}")
    st.stop()
st.sidebar.success(f"{n_files} files → {n_chunks} chunks")
if skipped:
    with st.sidebar.expander(f"Skipped {len(skipped)} library/build folders"):
        st.caption("RepoChat can't answer questions about code in these folders.")
        st.code("\n".join(skipped), language="text")

# --- Chat --------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": ..., ...} dicts

# Redraw the conversation so far (Streamlit reruns the script on every input).
for entry in st.session_state.messages:
    with st.chat_message(entry["role"]):
        # A normal if/else, not a one-line "a if x else b": Streamlit displays
        # the value of any bare expression, which drew a stray help table here.
        if entry["role"] == "assistant":
            show_answer(entry)
        else:
            st.markdown(entry["text"])

question = st.chat_input("Ask about the code, e.g. how are the test points sampled?")
if question and HOSTED:
    if len(question) > hosted.MAX_QUESTION_CHARS:
        st.error(f"Please keep questions under {hosted.MAX_QUESTION_CHARS:,} characters.")
        st.stop()
    # A visitor using their own key spends their quota, not the site's.
    if not own_key:
        asked = st.session_state.get("asked", 0)
        if asked >= hosted.QUESTIONS_PER_VISIT or not get_daily_limit().take():
            st.error(
                "The free question limit is reached. Add your own free Gemini key in the "
                "sidebar to keep going, or come back tomorrow."
            )
            st.stop()
        st.session_state.asked = asked + 1

if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner(f"Searching and asking {provider}..."):
                # ask=None means "use the normal provider and key".
                ask = partial(PROVIDERS["gemini"], api_key=own_key) if own_key else None
                result = answer_question(question, index, provider=provider, k=k, ask=ask)
        except LLMError as e:
            st.error(str(e))
            st.stop()
        # Store plain data (not objects) so the history redraws the same way.
        entry = {
            "role": "assistant",
            "text": result.text,
            "cited": result.cited,
            "invented": result.invented,
            "sources": [{"id": r.chunk.id, "name": r.chunk.name, "text": r.chunk.text}
                        for r in result.sources],
        }
        show_answer(entry)
    st.session_state.messages.append(entry)
