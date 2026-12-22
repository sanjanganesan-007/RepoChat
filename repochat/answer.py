"""Stage 5: Claude writes the answer from the retrieved chunks.

This is the "generation" half of RAG. The whole idea fits in three steps:

  1. Retrieve: hybrid search gives us the top k chunks for the question.
  2. Prompt:   we paste those chunks into a message, each wrapped in a tag
               that carries its id, e.g. <source id="src/data.py:53-66">.
  3. Generate: Claude answers using ONLY those sources and cites the ids
               it used, like [src/data.py:53-66].

Afterwards we check the citations: every id Claude cites must be one of the
sources we actually sent. A citation we never sent means the model made it
up, and we report it instead of hiding it.

Claude never sees the whole repo, only the k chunks. So if retrieval misses
the right code, the answer will be wrong or "I can't tell". When an answer
is bad, check the printed sources first: that tells you whether retrieval
(steps 1-4) or the answer (this file) is at fault.

Needs credentials: `ant auth login` (or set ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from repochat.bm25 import SearchResult

MODEL = "claude-opus-5-6"
TOP_K = 5  # how many chunks Claude gets to read
MAX_TOKENS = 16000  # room for the answer (and the model's thinking)

SYSTEM_PROMPT = """You answer questions about a code repository.

You are given numbered source excerpts from the repository, each in a
<source id="path:start-end"> tag. Answer using only what these sources show.

- After each claim, cite the source it came from in square brackets, using
  the exact id, e.g. [src/data.py:53-66].
- If the sources do not contain the answer, say so plainly and say which
  part is missing. Do not guess from general knowledge.
- Be concise: a short direct answer first, then the details that support it.
  Quote short code snippets when they make the answer clearer."""

# Matches citations like [src/data.py:53-66] in Claude's answer.
_CITATION_RE = re.compile(r"\[([^\[\]\s]+:\d+-\d+)\]")


@dataclass
class Answer:
    text: str
    sources: list[SearchResult]  # the chunks Claude was given, in rank order
    cited: list[str] = field(default_factory=list)  # ids Claude cited (valid ones)
    invented: list[str] = field(default_factory=list)  # ids cited but never sent


def build_user_message(question: str, results: list[SearchResult]) -> str:
    """Put the retrieved chunks and the question into one message.

    The sources come first and the question last: models answer long
    inputs better when the question is at the end.
    """
    parts = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        label = f' name="{c.name}"' if c.name else ""
        parts.append(f'<source index="{i}" id="{c.id}"{label}>\n{c.text}\n</source>')
    sources = "\n\n".join(parts)
    return f"{sources}\n\nQuestion: {question}"


def check_citations(text: str, results: list[SearchResult]) -> tuple[list[str], list[str]]:
    """Split the ids cited in `text` into (sent to Claude, not sent)."""
    sent = {r.chunk.id for r in results}
    cited, invented = [], []
    for cid in dict.fromkeys(_CITATION_RE.findall(text)):  # unique, in order
        (cited if cid in sent else invented).append(cid)
    return cited, invented


def answer_question(question: str, index, client=None, k: int = TOP_K) -> Answer:
    """Retrieve, prompt Claude, check citations.

    `index` is anything with `.search(question, k)` (normally a HybridIndex).
    `client` is an anthropic.Anthropic(); tests pass a fake one instead.
    """
    results = index.search(question, k=k)
    if client is None:
        import anthropic  # imported here so search-only use needs no SDK

        client = anthropic.Anthropic()  # reads `ant auth login` or ANTHROPIC_API_KEY

    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_message(question, results)}],
        # Medium effort is plenty for "read 5 snippets and explain".
        output_config={"effort": "medium"},
        # If a safety filter wrongly declines (rare for code questions), the
        # API retries on a fallback model inside the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    if response.stop_reason == "refusal":
        text = "Claude declined to answer this question."
    else:
        # The response can hold thinking blocks too; we only want the text.
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if response.stop_reason == "max_tokens":
            text += "\n\n[answer cut off: hit MAX_TOKENS]"

    cited, invented = check_citations(text, results)
    return Answer(text=text, sources=results, cited=cited, invented=invented)
