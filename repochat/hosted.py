"""Safety rules for running RepoChat as a public website.

On your own PC, you are the only user, so RepoChat trusts what you type. On a
public site anyone can type anything, and everything runs on one small shared
computer with your Gemini key on it. "Hosted mode" adds these rules:

  1. Only public GitHub links. A folder path would let a visitor read files on
     the server (including the file that holds the key).
  2. Size limits, so one huge repo can't use up the server's memory or disk.
  3. Question limits, so one visitor can't use up the day's free Gemini quota.

It is switched on by setting REPOCHAT_HOSTED=1. Without it, nothing in this
file is used and RepoChat works as it always has.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from repochat.chunker import Chunk, chunk_files
from repochat.loader import load_files

# The free server has roughly 0.7 to 2.7 GB of memory and at most 2 CPU cores.
# Embedding is the slow part: 1,500 chunks took over a minute on 4 cores.
MAX_CHUNKS = 1500
MAX_CLONE_MB = 100  # size on disk, including git's own files
CLONE_TIMEOUT = 90  # seconds
KEEP_REPOS = 3  # indexed repos kept in memory; the oldest is dropped first
KEEP_SECONDS = 6 * 60 * 60  # then index again, to pick up new commits

MAX_QUESTION_CHARS = 1000
QUESTIONS_PER_VISIT = 10  # one browser tab; reloading the page starts again
QUESTIONS_PER_DAY = 100  # everyone together, on the site's own key

# Where Streamlit Community Cloud puts an app's code.
_STREAMLIT_CLOUD_DIR = "/mount/src/"


class HostedError(ValueError):
    """The visitor asked for something the public site doesn't allow."""


def is_hosted() -> bool:
    """True when running as a public site.

    The second check is a safety net: if REPOCHAT_HOSTED is forgotten on
    Streamlit's servers, the site must not fall back to trusting visitors.
    """
    if os.environ.get("REPOCHAT_HOSTED", "").strip().lower() in ("1", "true", "yes"):
        return True
    return Path(__file__).resolve().as_posix().startswith(_STREAMLIT_CLOUD_DIR)


# --- Rule 1: only public GitHub links ------------------------------------------

# owner/repo from a github.com link. Anything after the repo name (/tree/main,
# ?tab=readme, #usage) is ignored, so a link copied from any page of it works.
_GITHUB_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/"
    r"([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9._-]+)(?:[/?#].*)?",
    re.IGNORECASE,
)


def clean_github_url(text: str) -> str:
    """Return https://github.com/owner/repo, or raise HostedError."""
    m = _GITHUB_RE.fullmatch(text.strip())
    if m:
        owner, name = m.group(1), m.group(2).removesuffix(".git")
        if name not in ("", ".", ".."):
            return f"https://github.com/{owner}/{name}"
    raise HostedError("Please paste a public GitHub link, like https://github.com/owner/repo")


# --- Rule 2: size limits ---------------------------------------------------------


def _folder_mb(folder: Path) -> float:
    total = 0
    for dirpath, _, filenames in os.walk(folder):
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass  # git deletes temporary files while we look
    return total / 1e6


def _clone(url: str, dest: Path) -> None:
    """git clone, stopped early if it gets too big or takes too long."""
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",  # private repo: fail, don't ask for a password
        "GIT_LFS_SKIP_SMUDGE": "1",  # don't download large binary files
    }
    process = subprocess.Popen(
        ["git", "clone", "--quiet", "--depth", "1", "--", url, str(dest)],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + CLONE_TIMEOUT
    try:
        while True:
            try:
                process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass  # still cloning
            if _folder_mb(dest) > MAX_CLONE_MB:
                raise HostedError(
                    f"This repository is over {MAX_CLONE_MB} MB, too big for the public site. "
                    "You can run RepoChat on your own computer for it."
                )
            if process.returncode is not None:
                break
            if time.monotonic() > deadline:
                raise HostedError("Downloading this repository took too long. Try a smaller one.")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    if process.returncode != 0:
        raise HostedError("Couldn't download it. Check the link, and that the repository is public.")


def load_github_chunks(url: str) -> tuple[list[Chunk], int, list[str]]:
    """Clone, read and chunk a repo. Returns (chunks, n_files, skipped_folders).

    The clone is deleted straight away: the chunks hold all the text we need.
    """
    folder = tempfile.mkdtemp(prefix="repochat-")
    try:
        dest = Path(folder) / "repo"
        _clone(url, dest)
        skipped: list[str] = []
        files = load_files(str(dest), skipped)
        chunks = chunk_files(files)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if not chunks:
        raise HostedError("No readable text or code files were found in this repository.")
    if len(chunks) > MAX_CHUNKS:
        raise HostedError(
            f"This repository splits into {len(chunks):,} chunks and the public site stops at "
            f"{MAX_CHUNKS:,}. You can run RepoChat on your own computer for it."
        )
    return chunks, len(files), skipped


# --- Rule 3: question limits -------------------------------------------------------


class DailyLimit:
    """Counts questions from all visitors and starts again at midnight UTC.

    The count lives in memory, so it also restarts when the site restarts.
    Google's own free-tier limit is the final stop.
    """

    def __init__(self, limit: int = QUESTIONS_PER_DAY):
        self.limit = limit
        self._day = None
        self._used = 0
        self._lock = threading.Lock()  # visitors run at the same time, in threads

    def take(self) -> bool:
        """Use up one question. False if none are left today."""
        today = datetime.now(timezone.utc).date()
        with self._lock:
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True
