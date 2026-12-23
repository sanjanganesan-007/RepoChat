"""Tests for the Streamlit page, run headless with Streamlit's AppTest.

Skipped if Streamlit isn't installed (it's optional: requirements-app.txt).
A tiny repo, a fake embedder and a fake model keep it offline and fast.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from repochat import llm, vectors  # noqa: E402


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
