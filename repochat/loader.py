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
    # Build output of STM32CubeIDE and Visual Studio. Matched with the capital
    # letter only: a lowercase "debug" folder is often a project's own code.
    "Debug", "Release",
}

# Other people's code, copied into the repo. It can be far bigger than the
# project itself, and then its chunks push the project's own code out of the
# search results. (In one STM32 repo, the word "sensor" matched the chip
# maker's timer library instead of the project's sensor code.)
# Matched in any letter case, so write these in lowercase.
#
# Only names that nearly always mean "library" belong here. Names like "lib"
# and "drivers" are left out because many projects keep their own code there.
LIBRARY_DIRS = {
    "third_party", "third-party", "thirdparty", "3rdparty",
    "bower_components", "site-packages", "pods",
    "cmsis", "middlewares",  # STM32: ARM's headers, and USB/RTOS libraries
}
LIBRARY_DIR_SUFFIXES = ("_hal_driver",)  # STM32F4xx_HAL_Driver, STM32L4xx_HAL_Driver, ...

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


def is_skipped_dir(name: str) -> bool:
    """True for folders we never look inside: tools, build output, libraries."""
    lower = name.lower()
    return name in SKIP_DIRS or lower in LIBRARY_DIRS or lower.endswith(LIBRARY_DIR_SUFFIXES)


def load_files(repo: str, skipped: list[str] | None = None) -> list[SourceFile]:
    """Return every indexable file in the repo, sorted by path.

    Pass a list as `skipped` to also find out which folders were left out:
    their paths are added to it, so the user can be told. Hidden folders
    (.git, .venv) and __pycache__ are skipped without being listed.
    """
    root = resolve_repo(repo)
    files: list[SourceFile] = []
    for dirpath, dirnames, filenames in os.walk(root):
        if skipped is not None:
            skipped.extend(
                (Path(dirpath) / d).relative_to(root).as_posix() for d in dirnames
                if is_skipped_dir(d) and not d.startswith((".", "__"))
            )
        # Editing dirnames in place tells os.walk not to descend into them.
        dirnames[:] = [d for d in dirnames if not is_skipped_dir(d)]
        for fname in filenames:
            full = Path(dirpath) / fname
            # A symlink is a file that points to another file. In someone else's
            # repo it could point outside it, at a private file on this computer.
            if full.is_symlink():
                continue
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
    if skipped is not None:
        skipped.sort()
    return files
