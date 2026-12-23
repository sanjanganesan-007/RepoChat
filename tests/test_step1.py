"""Tests for step 1. Run with: pytest -q

They use tiny in-memory files, so they need no network and no cloned repo.
"""

from repochat.bm25 import BM25Index, tokenize
from repochat.chunker import MAX_LINES, chunk_file
from repochat.loader import SourceFile

C_SOURCE = """#include "types.h"

int counter;

// Pick the next runnable process.
// Called forever by each CPU.
void
scheduler(void)
{
  for(;;){}
}

struct proc *
myproc(void)
{
  return 0;
}
"""


def test_c_functions_become_chunks():
    chunks = chunk_file(SourceFile("kernel/proc.c", C_SOURCE))
    names = [c.name for c in chunks if c.kind == "function"]
    assert names == ["scheduler", "myproc"]  # pointer return type handled too


def test_comment_above_function_is_kept():
    sched = next(c for c in chunk_file(SourceFile("proc.c", C_SOURCE)) if c.name == "scheduler")
    assert sched.text.startswith("// Pick the next runnable process.")
    assert sched.start_line == 5


def test_glue_keeps_includes_and_globals():
    glue = [c for c in chunk_file(SourceFile("proc.c", C_SOURCE)) if c.kind == "glue"]
    assert "#include" in glue[0].text and "int counter" in glue[0].text


def test_python_class_and_function():
    src = "class A:\n    pass\n\n@dec\ndef f():\n    return 1\n"
    chunks = chunk_file(SourceFile("x.py", src))
    assert [(c.kind, c.name) for c in chunks] == [("class", "A"), ("function", "f")]


def test_long_chunks_are_split():
    body = "\n".join(f"  x{i}();" for i in range(300))
    chunks = chunk_file(SourceFile("big.c", f"void big(void)\n{{\n{body}\n}}\n"))
    assert len(chunks) > 1
    assert all(c.end_line - c.start_line + 1 <= MAX_LINES for c in chunks)
    assert all(c.name == "big" for c in chunks)


def test_unknown_file_type_uses_windows():
    chunks = chunk_file(SourceFile("Makefile", "all:\n\tcc main.c\n"))
    assert [c.kind for c in chunks] == ["window"]


def test_tokenize_splits_identifiers():
    assert tokenize("copy_out allocProc") == ["copy_out", "copy", "out", "allocproc", "alloc", "proc"]


def test_bm25_finds_the_right_function():
    index = BM25Index(chunk_file(SourceFile("kernel/proc.c", C_SOURCE)))
    assert index.search("which process runs next scheduler")[0].chunk.name == "scheduler"


def test_any_language_repo_is_indexed(tmp_path):
    """Unknown languages are still loaded and chunked (as line windows)."""
    from repochat.chunker import chunk_files
    from repochat.loader import load_files

    (tmp_path / "app.js").write_text("function add(a, b) {\n  return a + b;\n}\n")
    (tmp_path / "Main.java").write_text("class Main {}\n")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\x00\x00")
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    files = load_files(str(tmp_path))
    assert [f.path for f in files] == ["Main.java", "app.js"]
    chunks = chunk_files(files)
    assert {c.kind for c in chunks} == {"window"}


def test_library_and_build_folders_are_skipped_and_reported(tmp_path):
    from repochat.loader import load_files

    for path in [
        "Core/Src/main.c",
        "Drivers/bmp280.c",  # the project's own driver: kept
        "Drivers/STM32F4xx_HAL_Driver/Src/tim.c",
        "Drivers/CMSIS/core.h",
        "Middlewares/usb.c",
        "Debug/main.su",
        "debug/trace.c",  # lowercase: usually the project's own code, kept
        "lib/filter.c",  # too generic a name to skip
        "Third_Party/json.c",
        "__pycache__/x.txt",
    ]:
        file = tmp_path / path
        # Windows and macOS see "debug" and "Debug" as one folder.
        if path == "debug/trace.c" and (tmp_path / "debug").exists():
            continue
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("int x;\n")

    skipped = []
    kept = {f.path for f in load_files(str(tmp_path), skipped)}
    assert {"Core/Src/main.c", "Drivers/bmp280.c", "lib/filter.c"} <= kept
    assert kept <= {"Core/Src/main.c", "Drivers/bmp280.c", "lib/filter.c", "debug/trace.c"}
    assert skipped == ["Debug", "Drivers/CMSIS", "Drivers/STM32F4xx_HAL_Driver",
                       "Middlewares", "Third_Party"]
