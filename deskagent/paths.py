"""Where deskagent looks for configuration, profiles and writable data.

Kept separate from :mod:`deskagent.config` so tests can redirect every path
by passing an explicit root instead of monkeypatching module globals.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = [
    "PACKAGE_DIR",
    "config_dir",
    "data_dir",
    "profile_dirs",
    "repo_root",
    "user_dir",
]

PACKAGE_DIR = Path(__file__).resolve().parent


def repo_root() -> Path:
    """The checkout root when running from source, else the package parent."""
    return PACKAGE_DIR.parent


def user_dir() -> Path:
    """Per-user directory for profiles, models and logs."""
    override = os.environ.get("DESKAGENT_HOME")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / "deskagent"
    elif sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "deskagent"
    else:
        base = os.environ.get("XDG_CONFIG_HOME")
        if base:
            return Path(base) / "deskagent"
    return Path.home() / ".deskagent"


def config_dir(root: Path | None = None) -> Path:
    """Directory holding ``default.yaml`` and ``prompts/``.

    ``DESKAGENT_CONFIG_DIR`` is authoritative when set: pointing it somewhere
    wrong should produce a clear error, not a silent fallback to another tree.
    Otherwise the given root, the working directory, the checkout and the user
    directory are searched in that order.
    """
    override = os.environ.get("DESKAGENT_CONFIG_DIR")
    if override:
        return Path(override).expanduser()

    candidates: list[Path] = []
    if root is not None:
        candidates.append(root / "config")
    candidates += [Path.cwd() / "config", repo_root() / "config", user_dir() / "config"]

    for candidate in candidates:
        if (candidate / "default.yaml").is_file():
            return candidate
    # Nothing found: report the most likely intended location so the error
    # message names a path the user recognises.
    return candidates[0]


def profile_dirs(root: Path | None = None) -> tuple[Path, ...]:
    """Directories searched for ``<profile>.yaml``, in priority order."""
    dirs: list[Path] = []
    override = os.environ.get("DESKAGENT_PROFILE_DIR")
    if override:
        dirs.append(Path(override).expanduser())
    if root is not None:
        dirs.append(root / "profiles")
    dirs += [Path.cwd() / "profiles", repo_root() / "profiles", user_dir() / "profiles"]

    seen: set[Path] = set()
    unique: list[Path] = []
    for directory in dirs:
        if directory not in seen:
            seen.add(directory)
            unique.append(directory)
    return tuple(unique)


def data_dir(root: Path | None = None) -> Path:
    """Writable base for ``logs/``, ``captures/`` and downloaded models."""
    override = os.environ.get("DESKAGENT_DATA_DIR")
    if override:
        return Path(override).expanduser()
    base = root if root is not None else repo_root()
    if (base / "pyproject.toml").is_file():
        # Running from a checkout: keep artefacts beside the code (gitignored).
        return base
    return user_dir()
