"""Stage 2: split files into chunks.

Why chunk at all? Retrieval works on pieces of text. If a piece is a whole
file, the search can't point at the right spot. If it's a random 40 lines,
it may cut a function in half. So for code we split on real boundaries:
one chunk per function (or class), found with tree-sitter.

How it works for a C or Python file:
  1. tree-sitter parses the file into a syntax tree.
  2. We walk the *top-level* nodes of that tree, in order.
  3. Each function/class becomes its own chunk (with the comment right above it).
  4. Everything in between (#includes, globals, structs, macros) is collected
     into "glue" chunks so nothing is lost.
  5. Any chunk that is still too long is cut into overlapping line windows.

Files we can't parse (Makefile, assembly, README, ...) are cut into line
windows directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import tree_sitter_c
import tree_sitter_python
from tree_sitter import Language, Node, Parser

from repochat.loader import SourceFile

MAX_LINES = 120  # longer chunks get split into windows
WINDOW_LINES = 60  # size of a window when splitting
WINDOW_OVERLAP = 10  # lines shared between neighbouring windows


@dataclass
class Chunk:
    path: str  # file it came from, e.g. "kernel/proc.c"
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    kind: str  # "function", "class", "glue", or "window"
    name: str  # function/class name if known, else ""
    text: str

    @property
    def id(self) -> str:
        """Stable label used in search results and citations."""
        return f"{self.path}:{self.start_line}-{self.end_line}"


# --- Language setup -------------------------------------------------------
# To support a new language: pip install tree-sitter-<lang>, add its
# extensions here, and list which node types count as "functions".

_LANGUAGES = {
    "c": Language(tree_sitter_c.language()),
    "python": Language(tree_sitter_python.language()),
}
_EXT_TO_LANG = {".c": "c", ".h": "c", ".py": "python"}

# Top-level node types that become their own chunk, per language.
_DEFINITION_TYPES = {
    "c": {"function_definition": "function"},
    "python": {
        "function_definition": "function",
        "class_definition": "class",
        "decorated_definition": "function",  # @decorator + def/class
    },
}


def chunk_file(f: SourceFile) -> list[Chunk]:
    """Split one file into chunks."""
    ext = "." + f.path.rsplit(".", 1)[-1] if "." in f.path else ""
    lang = _EXT_TO_LANG.get(ext)
    if lang is None:
        chunks = _window_chunks(f.path, f.text, start_line=1, kind="window")
    else:
        chunks = _syntax_chunks(f, lang)
    # Final safety net: no chunk longer than MAX_LINES.
    out: list[Chunk] = []
    for c in chunks:
        if c.end_line - c.start_line + 1 > MAX_LINES:
            for w in _window_chunks(c.path, c.text, c.start_line, kind=c.kind):
                w.name = c.name
                out.append(w)
        else:
            out.append(c)
    return out


def chunk_files(files: list[SourceFile]) -> list[Chunk]:
    """Chunk every file, skipping empty chunks."""
    return [c for f in files for c in chunk_file(f) if c.text.strip()]


# --- Syntax-aware chunking -----------------------------------------------


def _syntax_chunks(f: SourceFile, lang: str) -> list[Chunk]:
    parser = Parser(_LANGUAGES[lang])
    source = f.text.encode("utf-8")
    tree = parser.parse(source)
    lines = f.text.splitlines()
    def_types = _DEFINITION_TYPES[lang]

    chunks: list[Chunk] = []
    glue: list[Node] = []  # top-level nodes waiting to become a glue chunk

    def make_chunk(start_row: int, end_row: int, kind: str, name: str) -> Chunk:
        # tree-sitter rows are 0-based; we store 1-based line numbers.
        text = "\n".join(lines[start_row : end_row + 1])
        return Chunk(f.path, start_row + 1, end_row + 1, kind, name, text)

    def flush_glue() -> None:
        if glue:
            chunks.append(
                make_chunk(glue[0].start_point.row, glue[-1].end_point.row, "glue", "")
            )
            glue.clear()

    for node in tree.root_node.children:
        if node.type not in def_types:
            glue.append(node)
            continue

        # Pull the comment(s) directly above the function into its chunk.
        # They usually explain what the function does, which helps search.
        start_row = node.start_point.row
        while glue and glue[-1].type == "comment" and glue[-1].end_point.row >= start_row - 1:
            start_row = glue.pop().start_point.row

        flush_glue()
        chunks.append(
            make_chunk(start_row, node.end_point.row, def_types[node.type], _node_name(node))
        )

    flush_glue()
    return chunks


def _node_name(node: Node) -> str:
    """Find the name of a function/class node.

    Python: the node has a `name` field.
    C:      the name is buried in the declarator, e.g.
            `struct proc *myproc(void)` ->
            pointer_declarator -> function_declarator -> identifier "myproc".
    """
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        return _node_name(inner) if inner else ""
    name = node.child_by_field_name("name")
    if name is not None:
        return name.text.decode()
    decl = node.child_by_field_name("declarator")
    while decl is not None:
        if decl.type in ("identifier", "field_identifier"):
            return decl.text.decode()
        decl = decl.child_by_field_name("declarator")
    return ""


# --- Plain line windows (fallback) ---------------------------------------


def _window_chunks(path: str, text: str, start_line: int, kind: str) -> list[Chunk]:
    """Cut text into overlapping windows of WINDOW_LINES lines."""
    lines = text.splitlines()
    chunks: list[Chunk] = []
    step = WINDOW_LINES - WINDOW_OVERLAP
    for i in range(0, max(len(lines), 1), step):
        piece = lines[i : i + WINDOW_LINES]
        if not piece:
            break
        chunks.append(
            Chunk(path, start_line + i, start_line + i + len(piece) - 1, kind, "", "\n".join(piece))
        )
        if i + WINDOW_LINES >= len(lines):
            break
    return chunks
