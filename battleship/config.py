"""Central configuration for the whole project.

Every tunable parameter lives in :class:`Config`.  The dataclass is frozen so a
configuration handed to a game, an agent or a worker process can never be
mutated by accident.  Use :func:`dataclasses.replace` (or :meth:`Config.with_`)
to derive a modified copy.

The same object is built by the CLI (``python -m battleship.play`` /
``python -m battleship.experiments``) and by the Tkinter GUI, so every
experiment and every interactive game is described by exactly one settings
record.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

#: Enemy model identifiers used everywhere (real enemies and assumed models).
ENEMIES: tuple[str, ...] = ("E0", "E1", "E2")

#: Belief / baseline agent identifiers.
AGENTS: tuple[str, ...] = ("B1", "B2", "P0", "P1", "P2", "P3")

#: Agents that maintain a belief distribution over the 4*n^2 hidden states.
BELIEF_AGENTS: tuple[str, ...] = ("P0", "P1", "P2", "P3")

#: Human readable long names (used by the GUI and the README).
AGENT_NAMES: dict[str, str] = {
    "B1": "B1 Random Salvo",
    "B2": "B2 Last-Known-Position",
    "P0": "P0 Belief (no prediction)",
    "P1": "P1 Belief (random-motion model)",
    "P2": "P2 Belief (matched model)",
    "P3": "P3 Belief (matched + tolerance)",
}

ENEMY_NAMES: dict[str, str] = {
    "E0": "E0 Drifter (uniform random)",
    "E1": "E1 Dodger (flees last salvo)",
    "E2": "E2 Cautious (flees last 3 salvos)",
}

#: Default reveal probability: one salvo in thirty.
DEFAULT_REVEAL_P: float = 1.0 / 30.0


@dataclass(frozen=True)
class Config:
    """Immutable game/experiment configuration (all parameters in one place).

    Attributes
    ----------
    n:
        Board side length (board is ``n x n``).
    k:
        Number of shells fired per salvo (must be ``1 <= k <= n*n``).
    ship_hp:
        Hit points of the 2-cell enemy ship.  Every shell that lands on either
        ship cell removes one hit point; the ship sinks at 0.
    max_turns:
        Turn limit.  When the limit is reached the game ends as a failure.
    mode:
        ``"A"`` = hit/miss plus rare reveal; ``"B"`` = Mode A plus a radar
        report on every turn after the ship has moved.
    reveal_p:
        Probability that a salvo reveals the ship's position (pre-move).
    radar_p:
        Probability that a Mode-B radar report names the true head cell;
        otherwise a uniformly random neighbouring cell is reported.
    allow_backward:
        Whether the backward action is offered to the enemy ship.
    agent:
        Agent identifier (one of :data:`AGENTS`).
    enemy:
        Real enemy identifier (one of :data:`ENEMIES`).
    assumed_enemy:
        Optional enemy model assumed by a belief agent (used for P2/P3
        mismatch experiments, e.g. ``P2@E1`` against a real E2).  ``None``
        means "assume the real enemy".
    p3_tolerance:
        Absolute marginal-probability tolerance used by P3 to pick randomly
        among nearly equal cells.
    seed:
        Base random seed.  Experiment game ``i`` uses the seed pair
        ``(seed, i)`` via ``numpy.random.SeedSequence([seed, i])``.
    """

    # --- board / rules -----------------------------------------------------
    n: int = 10
    k: int = 3
    ship_hp: int = 3
    max_turns: int = 60
    mode: str = "A"
    reveal_p: float = DEFAULT_REVEAL_P
    radar_p: float = 0.7
    allow_backward: bool = False

    # --- agents / enemies --------------------------------------------------
    agent: str = "P2"
    enemy: str = "E1"
    assumed_enemy: str | None = None
    p3_tolerance: float = 0.05

    # --- reproducibility ---------------------------------------------------
    seed: int = 12345

    def __post_init__(self) -> None:
        # ints are validated first so error messages are easy to read
        if not isinstance(self.n, int) or self.n < 4:
            raise ValueError("n (board size) must be an integer >= 4")
        if not isinstance(self.k, int) or not 1 <= self.k <= self.n * self.n:
            raise ValueError("k must be an integer with 1 <= k <= n*n")
        if not isinstance(self.ship_hp, int) or self.ship_hp < 1:
            raise ValueError("ship_hp must be an integer >= 1")
        if not isinstance(self.max_turns, int) or self.max_turns < 1:
            raise ValueError("max_turns must be an integer >= 1")
        if self.mode not in ("A", "B"):
            raise ValueError("mode must be 'A' or 'B'")
        if not 0.0 <= float(self.reveal_p) <= 1.0:
            raise ValueError("reveal_p must lie in [0, 1]")
        if not 0.0 <= float(self.radar_p) <= 1.0:
            raise ValueError("radar_p must lie in [0, 1]")
        if not isinstance(self.allow_backward, bool):
            raise TypeError("allow_backward must be a bool")
        if self.agent not in AGENTS:
            raise ValueError(f"agent must be one of {AGENTS}, got {self.agent!r}")
        if self.enemy not in ENEMIES:
            raise ValueError(f"enemy must be one of {ENEMIES}, got {self.enemy!r}")
        if self.assumed_enemy is not None and self.assumed_enemy not in ENEMIES:
            raise ValueError(
                f"assumed_enemy must be None or one of {ENEMIES}, "
                f"got {self.assumed_enemy!r}"
            )
        if float(self.p3_tolerance) < 0.0:
            raise ValueError("p3_tolerance must be >= 0")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")

    # -- convenience helpers ------------------------------------------------
    @property
    def num_cells(self) -> int:
        """Number of board cells ``n*n``."""
        return self.n * self.n

    @property
    def num_states(self) -> int:
        """Number of hidden states ``(head cell, heading)`` = ``4*n*n``."""
        return 4 * self.n * self.n

    @property
    def effective_assumed_enemy(self) -> str:
        """Enemy model a belief agent should assume (defaults to the real one)."""
        return self.assumed_enemy if self.assumed_enemy is not None else self.enemy

    def with_(self, **changes: Any) -> "Config":
        """Return a validated copy of this config with ``changes`` applied."""
        return replace(self, **changes)

    def as_dict(self) -> dict[str, Any]:
        """Plain dictionary (handy for CSV metadata and tests)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


def config_from_dict(values: dict[str, Any]) -> Config:
    """Build a :class:`Config` from a dictionary, ignoring unknown keys."""
    valid = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in values.items() if k in valid})


def agent_label(agent: str, assumed_enemy: str | None, real_enemy: str) -> str:
    """Human-readable agent label, e.g. ``P2`` or ``P2@E1``.

    A suffix ``@Ex`` is added only when the assumed model differs from the
    real enemy (which is exactly the mismatch case).
    """
    if assumed_enemy is not None and assumed_enemy != real_enemy:
        return f"{agent}@{assumed_enemy}"
    return agent


def parse_probability(text: str | float) -> float:
    """Parse a probability given as a decimal or a fraction (``"1/30"``).

    Used by the CLI and the GUI's reveal-probability field.  No ``eval`` is
    involved: only ``a/b`` fractions and plain decimals are accepted.
    """
    if isinstance(text, (int, float)):
        value = float(text)
    else:
        raw = str(text).strip()
        if not raw:
            raise ValueError("empty probability")
        if "/" in raw:
            parts = raw.split("/")
            if len(parts) != 2:
                raise ValueError(f"invalid fraction {text!r}")
            try:
                numerator = float(parts[0].strip())
                denominator = float(parts[1].strip())
            except ValueError as exc:
                raise ValueError(f"invalid fraction {text!r}") from exc
            if denominator == 0.0:
                raise ValueError("probability denominator must not be zero")
            value = numerator / denominator
        else:
            try:
                value = float(raw)
            except ValueError as exc:
                raise ValueError(f"invalid probability {text!r}") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"probability must lie in [0, 1], got {value!r}")
    return value


def parse_agents_arg(text: str) -> list[str]:
    """Parse a comma separated CLI agent list, validating each entry."""
    result = []
    for token in text.split(","):
        name = token.strip().upper()
        if not name:
            continue
        if name not in AGENTS:
            raise ValueError(f"unknown agent {name!r}; choose from {AGENTS}")
        result.append(name)
    if not result:
        raise ValueError("empty agent list")
    return result
