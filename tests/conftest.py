"""Shared fixtures.

Every test runs with a clean ``DESKAGENT_*`` environment so a developer's own
``.env`` or exported keys can never change a result -- or leak into a failure
message.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("DESKAGENT_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def config_root(tmp_path: Path):
    """Build a throwaway config tree and return its root."""

    def _build(
        defaults: dict[str, Any] | None = None,
        profiles: dict[str, dict[str, Any]] | None = None,
    ) -> Path:
        config_dir = tmp_path / "config"
        config_dir.mkdir(exist_ok=True)
        (config_dir / "default.yaml").write_text(
            yaml.safe_dump(defaults or {}, sort_keys=False), encoding="utf-8"
        )
        if profiles:
            profile_dir = tmp_path / "profiles"
            profile_dir.mkdir(exist_ok=True)
            for name, body in profiles.items():
                (profile_dir / f"{name}.yaml").write_text(
                    yaml.safe_dump(body, sort_keys=False), encoding="utf-8"
                )
        return tmp_path

    return _build


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def qt_app():
    """A Qt application on the offscreen platform, for tests that render.

    ``offscreen`` is what lets the painter be checked in CI: no display, no
    window ever mapped, but real fonts and a real raster engine, so what is
    asserted is the same code path that draws on the actual overlay.
    """
    pytest.importorskip("PySide6", reason="PySide6 is needed to render anything")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    yield app
