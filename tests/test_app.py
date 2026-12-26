"""Tests for the Streamlit page, run headless with Streamlit's AppTest.

Skipped if Streamlit isn't installed.
A tiny repo, a fake embedder and a fake model keep it offline and fast.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import streamlit as st  # noqa: E402

from repochat import hosted, llm, vectors  # noqa: E402
from repochat.chunker import chunk_files  # noqa: E402
from repochat.loader import SourceFile  # noqa: E402


class FakeEmbedder:
    name = "fake"

    def __init__(self, *args, **kwargs):
        pass

    def embed_documents(self, texts):
        return np.ones((len(texts), 4)) / 2

    def embed_query(self, text):
        return np.ones(4) / 2


def fake_gemini(system, user):
    return "It is computed in `add` [calc.py:1-2]."


@pytest.fixture
def app(tmp_path, monkeypatch):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    monkeypatch.setattr(vectors, "FastEmbedder", FakeEmbedder)
    monkeypatch.setattr(vectors, "VECTOR_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setitem(llm.PROVIDERS, "gemini", fake_gemini)
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.text_input[0].set_value(str(tmp_path)).run()
    return at


def test_empty_repo_box_asks_for_a_repo():
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    assert at.sidebar.text_input[0].value == ""
    assert "Enter a GitHub URL" in at.info[0].value
    assert len(at.chat_input) == 0  # nothing to chat about yet


def test_page_indexes_the_repo(app):
    assert not app.exception
    assert "1 files → 1 chunks" in app.sidebar.success[0].value


def test_question_shows_answer_and_cited_source(app):
    app.chat_input[0].set_value("how is add computed?").run()
    assert not app.exception
    texts = [m.value for m in app.markdown]
    assert any("[calc.py:1-2]" in t for t in texts)
    assert any("calc.py:1-2" in t and "cited" in t for t in texts)
    assert app.code[0].value.startswith("def add")


def test_old_questions_redraw_without_a_help_table(app):
    app.chat_input[0].set_value("how is add computed?").run()
    app.chat_input[0].set_value("and what does it return?").run()  # redraws the first one
    assert not app.exception
    assert [m.name for m in app.chat_message] == ["user", "assistant"] * 2
    # Streamlit's automatic display of an object shows up as a "help_info" element.
    assert len(app.get("help_info")) == 0


def test_skipped_folders_are_listed(app, tmp_path):
    assert len(app.sidebar.expander) == 0  # nothing skipped, nothing shown
    repo = tmp_path / "firmware"
    (repo / "Middlewares").mkdir(parents=True)
    (repo / "Middlewares" / "usb.c").write_text("int usb;\n")
    (repo / "main.c").write_text("int main(void) { return 0; }\n")
    app.sidebar.text_input[0].set_value(str(repo)).run()
    assert "Skipped 1" in app.sidebar.expander[0].label
    assert app.sidebar.code[0].value == "Middlewares"


# --- On the public website (REPOCHAT_HOSTED=1) ---------------------------------


@pytest.fixture
def site(monkeypatch, tmp_path):
    """The page in hosted mode, with a fake download, embedder and model."""
    keys = []  # the api_key of every call to the model

    def gemini(system, user, api_key=""):
        keys.append(api_key)
        return "It is computed in `add` [calc.py:1-2]."

    def fake_load(url):
        chunks = chunk_files([SourceFile("calc.py", "def add(a, b):\n    return a + b\n")])
        return chunks, 1, []

    monkeypatch.setenv("REPOCHAT_HOSTED", "1")
    monkeypatch.setattr(vectors, "FastEmbedder", FakeEmbedder)
    monkeypatch.setattr(vectors, "VECTOR_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(hosted, "load_github_chunks", fake_load)
    monkeypatch.setitem(llm.PROVIDERS, "gemini", gemini)
    st.cache_resource.clear()  # start with a full daily limit
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=60).run()
    yield at, keys
    st.cache_resource.clear()


def test_site_refuses_local_folders(site, tmp_path):
    at, _ = site
    at.sidebar.text_input[0].set_value(str(tmp_path)).run()
    assert "public GitHub link" in at.error[0].value
    assert len(at.chat_input) == 0
    assert len(at.sidebar.selectbox) == 0  # no choice of the paid model


def test_site_limits_questions_unless_you_bring_a_key(site, monkeypatch):
    monkeypatch.setattr(hosted, "QUESTIONS_PER_VISIT", 1)
    at, keys = site
    at.sidebar.text_input[0].set_value("https://github.com/a/b").run()
    at.chat_input[0].set_value("how is add computed?").run()
    assert not at.exception and not at.error
    at.chat_input[0].set_value("again?").run()
    assert "limit is reached" in at.error[0].value
    assert keys == [""]
    at.sidebar.text_input[1].set_value("their-key").run()
    at.chat_input[0].set_value("again?").run()
    assert not at.exception and not at.error
    assert keys == ["", "their-key"]


def test_site_daily_limit_covers_all_visitors(site, monkeypatch):
    at, keys = site
    monkeypatch.setattr(hosted.DailyLimit, "take", lambda self: False)
    at.sidebar.text_input[0].set_value("https://github.com/a/b").run()
    at.chat_input[0].set_value("how is add computed?").run()
    assert "limit is reached" in at.error[0].value
    assert keys == []
