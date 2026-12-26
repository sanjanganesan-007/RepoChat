"""Tests for the rules that apply only on the public website. No network."""

import subprocess
from pathlib import Path

import pytest

from repochat import hosted, llm
from repochat.loader import load_files


@pytest.mark.parametrize("link", [
    "https://github.com/pallets/flask",
    "github.com/pallets/flask/",
    "https://www.github.com/pallets/flask.git",
    " https://github.com/pallets/flask/tree/main/src?tab=readme#usage ",
])
def test_github_links_are_cleaned(link):
    assert hosted.clean_github_url(link) == "https://github.com/pallets/flask"


@pytest.mark.parametrize("bad", [
    "/etc", ".", "C:\\Users", "file:///etc", "git@github.com:a/b", "https://github.com/pallets",
    "https://github.com.evil.com/a/b", "https://evil.com/github.com/a/b",
    "https://user@github.com/a/b", "https://github.com/a/..", "--upload-pack=x",
    "https://github.com/a/b\n/etc",
])
def test_everything_else_is_refused(bad):
    with pytest.raises(hosted.HostedError):
        hosted.clean_github_url(bad)


def test_hosted_mode_is_off_by_default(monkeypatch):
    monkeypatch.delenv("REPOCHAT_HOSTED", raising=False)
    assert not hosted.is_hosted()
    monkeypatch.setenv("REPOCHAT_HOSTED", "1")
    assert hosted.is_hosted()


def test_hosted_mode_turns_on_by_itself_on_streamlit_cloud(monkeypatch):
    monkeypatch.delenv("REPOCHAT_HOSTED", raising=False)
    monkeypatch.setattr(hosted, "_STREAMLIT_CLOUD_DIR", Path(hosted.__file__).parent.as_posix())
    assert hosted.is_hosted()


@pytest.fixture
def git_repo(tmp_path):
    """A small local git repo to clone instead of a GitHub one."""
    repo = tmp_path / "origin"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    return repo.as_uri()


def test_clone_is_chunked_then_deleted(git_repo, tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(hosted.tempfile, "tempdir", str(scratch))
    chunks, n_files, _ = hosted.load_github_chunks(git_repo)
    assert n_files == 1 and chunks[0].id == "calc.py:1-2"
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("limit, message", [("MAX_CLONE_MB", "too big"), ("MAX_CHUNKS", "stops at")])
def test_big_repos_are_refused(git_repo, monkeypatch, limit, message):
    monkeypatch.setattr(hosted, limit, 0)
    with pytest.raises(hosted.HostedError, match=message):
        hosted.load_github_chunks(git_repo)


def test_missing_repo_gives_a_clear_message(tmp_path):
    with pytest.raises(hosted.HostedError, match="Check the link"):
        hosted.load_github_chunks((tmp_path / "nope").as_uri())


def test_daily_limit_runs_out_and_resets():
    limit = hosted.DailyLimit(2)
    assert [limit.take() for _ in range(3)] == [True, True, False]
    limit._day = None  # as if a new day had started
    assert limit.take()


def test_symlinks_are_not_followed(tmp_path):
    (tmp_path / "secret.txt").write_text("key")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.txt").write_text("hello")
    try:
        (repo / "link.txt").symlink_to(tmp_path / "secret.txt")
        (repo / "broken.txt").symlink_to(tmp_path / "nothing")
    except OSError:
        pytest.skip("Windows needs developer mode to create symlinks")
    assert [f.path for f in load_files(str(repo))] == ["a.txt"]


def test_bad_key_is_not_repeated_in_the_error():
    with pytest.raises(llm.LLMError) as e:
        llm.ask_gemini("s", "u", api_key="my key\nsecret")
    assert "secret" not in str(e.value)
