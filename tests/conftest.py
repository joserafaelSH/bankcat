"""Shared pytest fixtures."""

from collections.abc import Callable
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Absolute path to tests/fixtures, independent of the working directory."""
    return FIXTURES_DIR


@pytest.fixture
def fixture_path(fixtures_dir: Path) -> Callable[[str], Path]:
    """Resolve a fixture file name to its absolute path, failing if it doesn't exist."""

    def resolve(name: str) -> Path:
        path = fixtures_dir / name
        if not path.is_file():
            pytest.fail(f"Missing fixture file: {path}")
        return path

    return resolve
