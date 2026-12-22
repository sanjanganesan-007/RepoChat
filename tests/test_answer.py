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


def test_answer_question_with_a_fake_model():
    seen = {}

    def fake_ask(system, user):
        seen["system"], seen["user"] = system, user
        return "Points are drawn per region [src/data.py:53-66]."

    ans = answer_question("how is data sampled?", FakeIndex(), ask=fake_ask)
    assert ans.cited == ["src/data.py:53-66"] and ans.invented == []
    assert "make_synthetic" in seen["user"] and "cite" in seen["system"]


def test_gemini_text_skips_thoughts_and_flags_cutoffs():
    data = {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": "The answer."}]},
        "finishReason": "MAX_TOKENS"}]}
    text = llm._gemini_text(data)
    assert text.startswith("The answer.") and "cut off" in text


def test_gemini_blocked_prompt_is_reported():
    assert "blocked: SAFETY" in llm._gemini_text({"promptFeedback": {"blockReason": "SAFETY"}})


def test_gemini_without_key_explains_what_to_do(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="aistudio.google.com"):
        llm.ask_gemini("sys", "user")
