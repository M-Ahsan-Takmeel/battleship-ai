"""Shared pytest configuration and helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make sure the project root is importable when pytest is run from anywhere.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from battleship.config import Config  # noqa: E402


@pytest.fixture
def default_config() -> Config:
    """A small, cheap configuration used across tests."""
    return Config(n=6, k=2, ship_hp=3, max_turns=30, agent="HMM", enemy="E0", seed=7)
