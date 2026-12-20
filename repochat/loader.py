"""Stage 1: find the files we want to index.

Input:  a local folder path, or a git URL (https://github.com/owner/repo).
Output: a list of SourceFile objects (relative path + text).

Nothing clever here. We walk the folder, skip junk (build output, binaries,
huge files) and read everything else as text.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Where cloned repos are kept, so we don't re-download every run.
CACHE_DIR = Path(os.environ.get("REPOCHAT_CACHE", ".repochat_cache")) / "repos"

# Folders we never look inside.
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist"}

# File types we index. Anything else is ignored.
# Add an extension here to index more languages (see chunker.py for parsing).
TEXT_EXTENSIONS = {
    ".c", ".h", ".py", ".S", ".s", ".ld", ".md", ".txt", ".pl", ".sh", ".tex",
}
# Files with no extension that are still worth indexing.
TEXT_FILENAMES = {"Makefile", "README", "LICENSE"}

MAX_FILE_BYTES = 500_000  # skip generated / giant files


@dataclass
class SourceFile:
    path: str  # relative to repo root, e.g. "kernel/proc.c"
    text: str


def resolve_repo(repo: str) -> Path:
    """Turn a path or git URL into a local folder we can read."""
    if repo.startswith(("http://", "https://", "git@")):
        name = repo.rstrip("/").removesuffix(".git").split("/")[-1]
        dest = CACHE_DIR / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"Cloning {repo} -> {dest}")
            subprocess.run(["git", "clone", "--depth", "1", repo, str(dest)], check=True)
        return dest
    path = Path(repo).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Not a folder: {path}")
    return path


def load_files(repo: str) -> list[SourceFile]:
    """Return every indexable file in the repo, sorted by path."""
    root = resolve_repo(repo)
    files: list[SourceFile] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Editing dirnames in place tells os.walk not to descend into them.
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            full = Path(dirpath) / fname
            if full.suffix not in TEXT_EXTENSIONS and fname not in TEXT_FILENAMES:
                continue
            if full.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                text = full.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue  # probably binary
            files.append(SourceFile(path=full.relative_to(root).as_posix(), text=text))
    files.sort(key=lambda f: f.path)
    return files
