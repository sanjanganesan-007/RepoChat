"""Tests for answer.py and llm.py: fake models, no network, no API key."""

import pytest

from repochat import llm
from repochat.answer import answer_question, build_user_message, check_citations
from repochat.bm25 import SearchResult
from repochat.chunker import Chunk

RESULTS = [
    SearchResult(Chunk("src/data.py", 53, 66, "function", "make_synthetic", "def make_synthetic(): ..."), 1.0),
    SearchResult(Chunk("src/data.py", 1, 30, "glue", "", "REGIONS = {...}"), 0.5),
]


class FakeIndex:
    def search(self, query, k=5):
        return RESULTS[:k]


def test_prompt_has_every_source_and_the_question_last():
    msg = build_user_message("how is data sampled?", RESULTS)
    assert '<source index="1" id="src/data.py:53-66" name="make_synthetic">' in msg
    assert '<source index="2" id="src/data.py:1-30">' in msg
    assert msg.rstrip().endswith("Question: how is data sampled?")


def test_citations_are_checked_against_sent_sources():
    text = "Uniform sampling [src/data.py:53-66]. Also [src/nn_model.py:1-9]."
    cited, invented = check_citations(text, RESULTS)
    assert cited == ["src/data.py:53-66"]
    assert invented == ["src/nn_model.py:1-9"]


def test_narrower_range_inside_a_sent_chunk_is_valid():
    cited, invented = check_citations("See [src/data.py:55-65] and [src/data.py:60].", RESULTS)
    assert cited == ["src/data.py:53-66"] and invented == []


def test_grouped_citations_are_all_checked():
    # The exact form Gemini produced on the first live run.
    cited, invented = check_citations("Regions [src/data.py:1-30, 53-66].", RESULTS)
    assert cited == ["src/data.py:1-30", "src/data.py:53-66"] and invented == []
    # An invented range hidden in a group must still be caught.
    cited, invented = check_citations("[src/data.py:1-30, 900-950]", RESULTS)
    assert invented == ["src/data.py:900-950"]


def test_several_files_in_one_bracket():
    cited, invented = check_citations("[src/data.py:53-66; src/nn_model.py:1-9]", RESULTS)
    assert cited == ["src/data.py:53-66"] and invented == ["src/nn_model.py:1-9"]


def test_ordinary_brackets_are_not_citations():
    text = "dense: [-4.0, -1.5] and [2.0, 4.0]; gap [(0.5, 2.0)]; list [1, 2]"
    assert check_citations(text, RESULTS) == ([], [])


def test_answer_question_with_a_fake_model():
    seen = {}

    def fake_ask(system, user):
        seen["system"], seen["user"] = system, user
        return "Points are drawn per region [src/data.py:53-66]."

    ans = answer_question("how is data sampled?", FakeIndex(), ask=fake_ask)
    assert ans.cited == ["src/data.py:53-66"] and ans.invented == []
    assert "make_synthetic" in seen["user"] and "cite" in seen["system"]


def test_streamed_pieces_are_joined_and_thoughts_skipped():
    stream = [
        b'data: {"candidates": [{"content": {"parts": [{"text": "hmm", "thought": true}]}}]}\r\n',
        b"\r\n",
        b'data: {"candidates": [{"content": {"parts": [{"text": "The "}]}}]}\r\n',
        b"\r\n",
        b'data: {"candidates": [{"content": {"parts": [{"text": "answer."}]}, "finishReason": "STOP"}]}\r\n',
    ]
    assert llm._gemini_text(list(llm._read_sse(stream))) == "The answer."


def test_cut_off_answer_is_flagged():
    chunks = [{"candidates": [{"content": {"parts": [{"text": "Part"}]}, "finishReason": "MAX_TOKENS"}]}]
    assert "cut off" in llm._gemini_text(chunks)


def test_gemini_blocked_prompt_is_reported():
    assert "blocked: SAFETY" in llm._gemini_text([{"promptFeedback": {"blockReason": "SAFETY"}}])


def test_network_failures_become_clear_errors(monkeypatch):
    """A timeout while waiting for the reply must not crash with a traceback."""
    monkeypatch.setenv("GEMINI_API_KEY", "x")

    def slow_urlopen(*args, **kwargs):
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(llm.urllib.request, "urlopen", slow_urlopen)
    with pytest.raises(llm.LLMError, match="sent nothing"):
        llm.ask_gemini("sys", "user")

    def dropped(*args, **kwargs):
        raise ConnectionResetError("An existing connection was forcibly closed")

    monkeypatch.setattr(llm.urllib.request, "urlopen", dropped)
    with pytest.raises(llm.LLMError, match="dropped"):
        llm.ask_gemini("sys", "user")


def test_gemini_without_key_explains_what_to_do(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="aistudio.google.com"):
        llm.ask_gemini("sys", "user")
