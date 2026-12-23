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

# How many chunks the model gets to read. More chunks make it likelier that the
# right code is among them, but send more text (tokens) with every question.
TOP_K = 8

SYSTEM_PROMPT = """You answer questions about a code repository.

You are given numbered source excerpts from the repository, each in a
<source id="path:start-end"> tag. Answer using only what these sources show.

- After each claim, cite the source it came from in square brackets, using
  the exact id, e.g. [src/data.py:53-66]. One id per pair of brackets; for
  two sources write [src/a.py:1-30][src/b.py:5-9].
- If the sources do not contain the answer, say so plainly and say which
  part is missing. Do not guess from general knowledge.
- Be concise: a short direct answer first, then the details that support it.
  Quote short code snippets when they make the answer clearer.
- The answer is read in a plain terminal: write formulas as plain text
  (t = f(x) + sigma(x) * eps), not LaTeX, and avoid $...$."""

# Citations come in a few shapes, all inside [square brackets]:
#   [src/data.py:53-66]            exact id (what we ask for)
#   [src/data.py:55-65]            a narrower range inside a sent chunk
#   [src/data.py:1-30, 53-66]      several ranges of one file
#   [src/a.py:1-30; src/b.py:5-9]  several files
#   [src/data.py:60]               a single line
_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_WITH_PATH_RE = re.compile(r"^([^\s:\[\]]+):(\d+)(?:\s*-\s*(\d+))?$")  # path:a-b
_RANGE_ONLY_RE = re.compile(r"^(\d+)(?:\s*-\s*(\d+))?$")  # a-b (same file as before)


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


def parse_citations(text: str) -> list[tuple[str, int, int]]:
    """Find every cited (path, start, end) in the answer, in order.

    A bracket only counts as a citation if its first piece looks like
    `path:line` or `path:start-end`, so ordinary brackets such as
    [-4.0, -1.5] or [(0.5, 2.0)] are ignored.
    """
    found = []
    for inside in _BRACKET_RE.findall(text):
        path = None
        for piece in re.split(r"[,;]", inside):
            piece = piece.strip()
            m = _WITH_PATH_RE.match(piece)
            if m:
                path, a, b = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
            elif path and (m := _RANGE_ONLY_RE.match(piece)):
                a, b = int(m.group(1)), int(m.group(2) or m.group(1))  # reuse the path
            else:
                break  # not a citation (or the rest of this bracket isn't)
            found.append((path, a, b))
    return found


def check_citations(text: str, results: list[SearchResult]) -> tuple[list[str], list[str]]:
    """Check each citation against the chunks that were actually sent.

    Returns (cited, invented):
      cited    = ids of sent chunks the answer points into
      invented = cited ranges that fall outside every sent chunk
    A range counts as real if it lies inside a sent chunk of the same file,
    so citing 55-65 when 53-66 was sent is fine.
    """
    cited, invented = [], []
    for path, a, b in parse_citations(text):
        home = next(
            (r.chunk for r in results
             if r.chunk.path == path and r.chunk.start_line <= a and b <= r.chunk.end_line),
            None,
        )
        if home is not None:
            if home.id not in cited:
                cited.append(home.id)
        else:
            label = f"{path}:{a}-{b}" if a != b else f"{path}:{a}"
            if label not in invented:
                invented.append(label)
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
