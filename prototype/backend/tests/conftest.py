"""Shared fixtures. The app loads the real v3 model and features.parquet
once per session; every test isolates the narrative environment (no real
API key, a temporary cache directory) so nothing reaches the network."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from prototype.backend.app import main  # noqa: E402


@pytest.fixture(scope="session")
def client():
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def isolated_narrative_env(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("NARRATIVE_MODEL", raising=False)
    monkeypatch.delenv("NARRATIVE_TIMEOUT_S", raising=False)
    monkeypatch.setenv("NARRATIVE_CACHE_DIR", str(tmp_path / "narrative_cache"))
    return tmp_path / "narrative_cache"
