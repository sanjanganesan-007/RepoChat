"""Tests for answer.py with a fake Claude client: no network, no API key."""

from types import SimpleNamespace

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


class FakeClient:
    """Mimics client.beta.messages.create and records what it was sent."""

    def __init__(self, reply, stop_reason="end_turn"):
        self.sent = None
        self.reply, self.stop_reason = reply, stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.sent = kwargs
        blocks = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.reply)]
        return SimpleNamespace(content=blocks, stop_reason=self.stop_reason)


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


def test_answer_question_end_to_end_with_fake_client():
    client = FakeClient("Points are drawn per region [src/data.py:53-66].")
    ans = answer_question("how is data sampled?", FakeIndex(), client=client)
    assert ans.text == "Points are drawn per region [src/data.py:53-66]."  # thinking block skipped
    assert ans.cited == ["src/data.py:53-66"] and ans.invented == []
    assert "make_synthetic" in client.sent["messages"][0]["content"]


def test_refusal_is_reported_not_crashed():
    ans = answer_question("q", FakeIndex(), client=FakeClient("", stop_reason="refusal"))
    assert "declined" in ans.text
