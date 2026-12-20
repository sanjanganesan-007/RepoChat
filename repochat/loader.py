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
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist",
    ".idea", ".vscode", "target", "vendor",
}

# We index ANY file that reads as UTF-8 text, so RepoChat works on repos in
# any language (JS, Java, Go, ...). Languages that chunker.py knows (C, Python)
# get split by function; everything else falls back to line windows.
#
# These extensions are skipped: binaries, media, data dumps and lock files
# that are technically text but only add noise to search.
SKIP_EXTENSIONS = {
    # images / media / documents
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".svg", ".eps", ".pdf",
    ".mp3", ".mp4", ".wav", ".mov", ".ttf", ".woff", ".woff2",
    # archives / compiled
    ".zip", ".gz", ".tar", ".jar", ".so", ".o", ".a", ".dll", ".exe", ".pyc", ".class",
    # data and generated files
    ".csv", ".tsv", ".json", ".npy", ".npz", ".pkl", ".parquet", ".h5", ".ipynb",
    ".lock", ".map",
}
SKIP_FILENAMES = {"package-lock.json", "yarn.lock", "poetry.lock", "Cargo.lock"}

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
            if fname in SKIP_FILENAMES or full.suffix.lower() in SKIP_EXTENSIONS:
                continue
            if fname.endswith(".min.js"):
                continue
            if full.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                text = full.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue  # not UTF-8 text, probably binary
            if "\x00" in text:
                continue  # NUL bytes: binary that happened to decode
            files.append(SourceFile(path=full.relative_to(root).as_posix(), text=text))
    files.sort(key=lambda f: f.path)
    return files
