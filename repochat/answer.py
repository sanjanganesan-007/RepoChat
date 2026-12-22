"""Stage 5: a language model writes the answer from the retrieved chunks.

This is the "generation" half of RAG. The whole idea fits in three steps:

  1. Retrieve: hybrid search gives us the top k chunks for the question.
  2. Prompt:   we paste those chunks into a message, each wrapped in a tag
               that carries its id, e.g. <source id="src/data.py:53-66">.
  3. Generate: the model (Gemini by default, or Claude; see llm.py) answers
               using ONLY those sources and cites the ids it used, like
               [src/data.py:53-66].

Afterwards we check the citations: every id the model cites must be one of the
sources we actually sent. A citation we never sent means the model made it
up, and we report it instead of hiding it.

The model never sees the whole repo, only the k chunks. So if retrieval misses
the right code, the answer will be wrong or "I can't tell". When an answer
is bad, check the printed sources first: that tells you whether retrieval
(steps 1-4) or the answer (this file) is at fault.

Needs a key for the chosen provider: GEMINI_API_KEY (free) or Claude's
`ant auth login` / ANTHROPIC_API_KEY. See llm.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from repochat.bm25 import SearchResult
from repochat.llm import DEFAULT_PROVIDER, PROVIDERS

TOP_K = 5  # how many chunks the model gets to read

SYSTEM_PROMPT = """You answer questions about a code repository.

You are given numbered source excerpts from the repository, each in a
<source id="path:start-end"> tag. Answer using only what these sources show.

- After each claim, cite the source it came from in square brackets, using
  the exact id, e.g. [src/data.py:53-66].
- If the sources do not contain the answer, say so plainly and say which
  part is missing. Do not guess from general knowledge.
- Be concise: a short direct answer first, then the details that support it.
  Quote short code snippets when they make the answer clearer."""

# Matches citations like [src/data.py:53-66] in the answer.
_CITATION_RE = re.compile(r"\[([^\[\]\s]+:\d+-\d+)\]")


@dataclass
class Answer:
    text: str
    sources: list[SearchResult]  # the chunks the model was given, in rank order
    cited: list[str] = field(default_factory=list)  # ids the model cited (valid ones)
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
    """Split the ids cited in `text` into (sent to the model, not sent)."""
    sent = {r.chunk.id for r in results}
    cited, invented = [], []
    for cid in dict.fromkeys(_CITATION_RE.findall(text)):  # unique, in order
        (cited if cid in sent else invented).append(cid)
    return cited, invented


def answer_question(
    question: str, index, provider: str = DEFAULT_PROVIDER, k: int = TOP_K, ask=None
) -> Answer:
    """Retrieve, ask the model, check citations.

    `index` is anything with `.search(question, k)` (normally a HybridIndex).
    `provider` names a function in llm.PROVIDERS ("gemini" or "claude").
    `ask` overrides the provider with any (system, user) -> text function;
    tests pass a fake one so they need no network or key.
    """
    results = index.search(question, k=k)
    ask = ask or PROVIDERS[provider]
    text = ask(SYSTEM_PROMPT, build_user_message(question, results))
    cited, invented = check_citations(text, results)
    return Answer(text=text, sources=results, cited=cited, invented=invented)
