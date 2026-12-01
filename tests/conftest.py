"""Shared pytest fixtures for isolated SQLite and environment testing."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.database import DatabaseManager


@pytest.fixture()
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DatabaseManager:
    """Provide an isolated, initialized SQLite database per test."""
    db_file = tmp_path / "test_vaaniflow.db"
    monkeypatch.setenv("VAANIFLOW_DB_PATH", str(db_file))
    monkeypatch.setenv("VAANIFLOW_IGNORE_LOCAL_SECRETS", "1")
    db = DatabaseManager(db_path=db_file)
    db.initialize(seed_if_empty=True)
    return db
