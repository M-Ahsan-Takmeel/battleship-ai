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

#: The nine syllabus-aligned firing agents.
AGENTS: tuple[str, ...] = (
    "SEARCH",
    "GAME",
    "LP",
    "BAYES",
    "HMM",
    "QL",
    "CSP",
    "LOGIC",
    "GA",
)

#: Agents that expose an explicit belief distribution to plots and the GUI.
BELIEF_AGENTS: tuple[str, ...] = ("BAYES", "HMM")

#: Human readable names (used by the GUI, README and course mapping).
AGENT_NAMES: dict[str, str] = {
    "SEARCH": "SEARCH · BFS / DFS / UCS / A*",
    "GAME": "GAME · Minimax / Expectiminimax / Alpha-Beta",
    "LP": "LP · Mixed Strategy (Simplex)",
    "BAYES": "BAYES · Bayesian Network Filter",
    "HMM": "HMM · Hidden Markov Forward",
    "QL": "QL · Q-Learning (MDP / RL)",
    "CSP": "CSP · AC-3 / MRV / LCV",
    "LOGIC": "LOGIC · Propositional / FOL KB",
    "GA": "GA · Genetic Algorithm Heuristic",
}

#: Course week labels shown on the GUI agent cards and in docs.
AGENT_WEEKS: dict[str, str] = {
    "SEARCH": "Weeks 2–3",
    "GAME": "Weeks 4–5",
    "LP": "Weeks 5 & 11",
    "BAYES": "Week 6",
    "HMM": "Week 7",
    "QL": "Week 8",
    "CSP": "Week 10",
    "LOGIC": "Week 12",
    "GA": "Week 14",
}

#: Short course topic names.
AGENT_TOPICS: dict[str, str] = {
    "SEARCH": "Search",
    "GAME": "Game Theory",
    "LP": "Linear Programming",
    "BAYES": "Bayesian Networks",
    "HMM": "HMM Forward",
    "QL": "MDP / RL",
    "CSP": "CSP",
    "LOGIC": "Logic",
    "GA": "Genetic Algorithms",
}

#: Selectable algorithm methods (empty means use the agent default).
AGENT_METHODS: dict[str, tuple[str, ...]] = {
    "SEARCH": ("bfs", "dfs", "ucs", "astar"),
    "GAME": ("minimax", "expectiminimax", "alphabeta"),
}

DEFAULT_METHODS: dict[str, str] = {
    "SEARCH": "astar",
    "GAME": "alphabeta",
}

#: Source file implementing each agent (shown in docs and Settings).
AGENT_FILES: dict[str, str] = {
    "SEARCH": "battleship/search_agent.py",
    "GAME": "battleship/game_theory_agent.py",
    "LP": "battleship/lp_agent.py + battleship/simplex.py",
    "BAYES": "battleship/bayes_agent.py",
    "HMM": "battleship/hmm_agent.py",
    "QL": "battleship/qlearning_agent.py",
    "CSP": "battleship/csp_agent.py",
    "LOGIC": "battleship/logic_agent.py",
    "GA": "battleship/ga_agent.py",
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
        Optional enemy model assumed by the HMM agent (used for mismatch
        experiments, e.g. ``HMM@E1`` against a real E2).  ``None`` means
        "assume the real enemy".
    agent_method:
        Optional algorithm variant for agents that offer several methods
        (:data:`AGENT_METHODS`, e.g. ``"astar"`` for SEARCH or
        ``"alphabeta"`` for GAME).  Empty uses :data:`DEFAULT_METHODS`.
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
    agent: str = "HMM"
    enemy: str = "E1"
    assumed_enemy: str | None = None
    agent_method: str = ""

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
        if not isinstance(self.agent_method, str):
            raise TypeError("agent_method must be a string")
        method = self.agent_method.strip().lower()
        allowed = AGENT_METHODS.get(self.agent, ())
        if method:
            if method not in allowed:
                raise ValueError(
                    f"agent_method {self.agent_method!r} is not valid for "
                    f"{self.agent}; choose from {allowed or ('',)}"
                )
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
        """Enemy model a predictive agent should assume (defaults to real)."""
        return self.assumed_enemy if self.assumed_enemy is not None else self.enemy

    @property
    def effective_method(self) -> str:
        """Algorithm method for agents that offer choices (empty otherwise)."""
        if self.agent_method.strip():
            return self.agent_method.strip().lower()
        return DEFAULT_METHODS.get(self.agent, "")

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
    """Human-readable agent label, e.g. ``HMM`` or ``HMM@E1``.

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
