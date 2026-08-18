"""Guards on what may be committed.

deskagent is public, but the author's own provider endpoint and model slugs are
not. These tests fail the build if a private profile or a key ever gets tracked,
which is a check no amount of care in a commit message can replace.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

# Assembled at runtime on purpose: this file is itself tracked, so a literal
# would make the very test that forbids the marker the thing that trips it.
PRIVATE_MARKERS = ("rin" + "dri",)

MAX_SCAN_BYTES = 512 * 1024
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".ico", ".gif", ".wav", ".onnx", ".bin", ".pdf"}


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def committable_files(repo_root: Path) -> list[str]:
    """Everything ``git add -A`` would stage: tracked plus unignored new files.

    Deliberately wider than ``git ls-files``. The question these tests answer is
    "could a private file reach a commit", and that has to hold before the first
    commit exists, not only after.
    """
    result = _git(repo_root, "ls-files", "--cached", "--others", "--exclude-standard")
    if result.returncode != 0:
        pytest.skip(f"not a usable git checkout: {result.stderr.strip()}")
    return [line for line in result.stdout.splitlines() if line.strip()]


def test_no_committable_path_mentions_a_private_marker(committable_files):
    offenders = [
        path
        for path in committable_files
        if any(marker in path.lower() for marker in PRIVATE_MARKERS)
    ]

    assert offenders == [], f"private filenames could be committed: {offenders}"


def test_no_committable_file_content_mentions_a_private_marker(repo_root, committable_files):
    offenders: list[str] = []
    for relative in committable_files:
        path = repo_root / relative
        if path.suffix.lower() in SKIP_SUFFIXES or not path.is_file():
            continue
        if path.stat().st_size > MAX_SCAN_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        if any(marker in text for marker in PRIVATE_MARKERS):
            offenders.append(relative)

    # This file names the markers by construction.
    offenders = [p for p in offenders if Path(p).name != Path(__file__).name]

    assert offenders == [], f"private references found in committable files: {offenders}"


def test_only_the_example_profile_is_committable(committable_files):
    profiles = sorted(p for p in committable_files if p.startswith("profiles/"))

    assert profiles == ["profiles/example.yaml"]


def test_no_env_file_is_committable(committable_files):
    offenders = [
        p for p in committable_files if Path(p).name.startswith(".env") and p != ".env.example"
    ]

    assert offenders == []


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        "profiles/mine.yaml",
        "profiles/private.yml",
        "logs/deskagent.log",
        "captures/screen.png",
        "consent.json",
        "deskagent.local.yaml",
    ],
)
def test_private_paths_are_gitignored(repo_root, path):
    result = _git(repo_root, "check-ignore", "-q", "--no-index", path)

    if result.returncode == 128:
        pytest.skip("git check-ignore unavailable here")
    assert result.returncode == 0, f"{path} is not ignored; it could be committed by accident"


def test_the_example_profile_is_not_gitignored(repo_root):
    result = _git(repo_root, "check-ignore", "-q", "--no-index", "profiles/example.yaml")

    if result.returncode == 128:
        pytest.skip("git check-ignore unavailable here")
    assert result.returncode == 1, "profiles/example.yaml must stay committable"


def test_the_example_env_file_documents_the_key_without_a_value(repo_root):
    lines = (repo_root / ".env.example").read_text(encoding="utf-8").splitlines()
    assignments = [line for line in lines if "=" in line and not line.lstrip().startswith("#")]

    assert assignments, ".env.example should list the variables to set"
    for line in assignments:
        _, _, value = line.partition("=")
        assert value.strip() == "", f".env.example must not carry a real value: {line!r}"
