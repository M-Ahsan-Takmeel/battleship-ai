"""Tests for the frozen Config dataclass."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from battleship.config import Config, parse_agents_arg


def test_config_is_frozen() -> None:
    cfg = Config()
    with pytest.raises(FrozenInstanceError):
        cfg.k = 5  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.reveal_p = 0.5  # type: ignore[misc]


def test_with_returns_new_validated_copy() -> None:
    cfg = Config()
    other = cfg.with_(k=1, ship_hp=2)
    assert other.k == 1 and other.ship_hp == 2
    assert cfg.k == 3 and cfg.ship_hp == 3
    assert other == replace(cfg, k=1, ship_hp=2)


def test_effective_assumed_enemy() -> None:
    assert Config(enemy="E2").effective_assumed_enemy == "E2"
    assert Config(enemy="E2", assumed_enemy="E1").effective_assumed_enemy == "E1"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": 3},
        {"k": 0},
        {"k": 101},
        {"ship_hp": 0},
        {"max_turns": 0},
        {"mode": "C"},
        {"reveal_p": -0.1},
        {"reveal_p": 1.1},
        {"radar_p": -0.01},
        {"radar_p": 2.0},
        {"enemy": "E9"},
        {"agent": "X1"},
        {"assumed_enemy": "E7"},
        {"p3_tolerance": -1e-3},
        {"seed": -1},
        {"allow_backward": 1},
    ],
)
def test_invalid_config_rejected(kwargs: dict) -> None:
    with pytest.raises((ValueError, TypeError)):
        Config(**kwargs)


def test_parse_agents_arg() -> None:
    assert parse_agents_arg("B1, b2,P2") == ["B1", "B2", "P2"]
    with pytest.raises(ValueError):
        parse_agents_arg("B1,NOPE")
    with pytest.raises(ValueError):
        parse_agents_arg(" , ")
