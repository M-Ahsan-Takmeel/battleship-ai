"""Firing agents: two baselines and four belief-tracking variants.

Turn protocol
-------------
``choose_salvo()`` returns ``k`` distinct cell indices.  After the environment
has resolved the turn, ``observe(obs)`` is called with an
:class:`~battleship.game.Observation` (salvo, per-shell hit flags, optional
reveal of the pre-move state, optional radar report).  A belief agent uses
``observe`` to fold the salvo, the hit/miss information, the reveal, the
prediction step and the radar into the belief for the *next* turn.

Belief agent variants
---------------------
``P0``  no prediction step: the ship is assumed to stay where it was.
``P1``  prediction with a random-movement model (E0).
``P2``  prediction with the enemy's real rule (matched), or with an assumed
        model from ``Config.assumed_enemy`` / ``P2@Ex``.
``P3``  P2 plus random firing among cells whose marginal probability lies
        within ``Config.p3_tolerance`` of the best remaining cell.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .config import AGENTS, BELIEF_AGENTS, Config
from .enemies import (
    action_probabilities,
    propagate_belief,
    radar_likelihood,
    uniform_action_probs,
)
from .game import Observation
from .transitions import TransitionTables


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------
def uniform_belief(tables: TransitionTables) -> np.ndarray:
    """Uniform distribution over all valid hidden states."""
    belief = tables.valid_state.astype(np.float64)
    belief /= belief.sum()
    return belief


def normalise_or_uniform(belief: np.ndarray, tables: TransitionTables) -> np.ndarray:
    """Normalise a non-negative belief vector; reset to uniform if all zero."""
    total = float(belief.sum())
    if total > 0.0:
        return belief / total
    return uniform_belief(tables)


def belief_entropy(belief: np.ndarray) -> float:
    """Shannon entropy of a belief in bits (0 = certain, log2(S) = uniform)."""
    p = belief[belief > 0.0]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def select_top_k(
    scores: np.ndarray,
    k: int,
    rng: np.random.Generator,
    tolerance: float | None = None,
) -> list[int]:
    """Pick ``k`` distinct cells with the highest scores.

    With ``tolerance=None`` exact ties are broken uniformly at random.
    With a tolerance, each pick is drawn uniformly from all remaining cells
    whose score is at least ``best - tolerance`` (P3's nearly-equal rule).
    """
    work = np.array(scores, dtype=np.float64, copy=True)
    chosen: list[int] = []
    for _ in range(k):
        best = work.max()
        if tolerance is None:
            candidates = np.flatnonzero(work == best)
        else:
            candidates = np.flatnonzero(work >= best - tolerance)
        if len(candidates) > 1:
            pick = int(candidates[int(rng.integers(0, len(candidates)))])
        else:
            pick = int(candidates[0])
        chosen.append(pick)
        work[pick] = -np.inf  # chosen cells cannot be picked again
    return chosen


def update_belief_with_observation(
    belief: np.ndarray,
    tables: TransitionTables,
    salvo: Sequence[int],
    hits: Sequence[bool],
    reveal: int | None,
) -> np.ndarray:
    """Bayes update for hit/miss information and the optional reveal.

    * A miss zeroes every state that covers the missed cell.
    * A hit keeps only states that cover the hit cell.
    * A reveal collapses the belief to the single revealed state.
    * The result is normalised; if nothing remains the belief resets to uniform.
    """
    if reveal is not None:
        if 0 <= reveal < tables.num_states and bool(tables.valid_state[reveal]):
            collapsed = np.zeros(tables.num_states, dtype=np.float64)
            collapsed[reveal] = 1.0
            return collapsed
        return uniform_belief(tables)

    hit_cells = [int(c) for c, h in zip(salvo, hits) if h]
    miss_cells = [int(c) for c, h in zip(salvo, hits) if not h]

    allowed = tables.valid_state.copy()
    if miss_cells:
        # A state is impossible if it occupies any cell that was declared a miss.
        allowed &= ~tables.cover[:, miss_cells].any(axis=1)
    if hit_cells:
        # Every hit cell must be covered by the state.
        allowed &= tables.cover[:, hit_cells].all(axis=1)

    updated = np.where(allowed, belief, 0.0)
    return normalise_or_uniform(updated, tables)


# ---------------------------------------------------------------------------
# Agent base class
# ---------------------------------------------------------------------------
class Agent:
    """Common interface for all firing agents."""

    uses_belief: bool = False

    def __init__(
        self,
        config: Config,
        tables: TransitionTables,
        rng: np.random.Generator,
    ) -> None:
        self.config = config
        self.tables = tables
        self.rng = rng
        self.entropy_history: list[float] = []

    def choose_salvo(self) -> list[int]:
        """Return the k distinct cells to fire at this turn."""
        raise NotImplementedError

    def observe(self, obs: Observation) -> None:
        """Absorb the outcome of the turn (default: nothing to do)."""

    @property
    def belief(self) -> np.ndarray | None:
        """Current belief over hidden states, or ``None`` for baselines."""
        return None

    @property
    def marginals(self) -> np.ndarray | None:
        """Marginal probability that each cell contains part of the ship."""
        return None

    @property
    def belief_entropy(self) -> float | None:
        """Entropy (bits) of the current belief, or ``None`` for baselines."""
        return None


# ---------------------------------------------------------------------------
# B1: Random Salvo
# ---------------------------------------------------------------------------
class RandomSalvoAgent(Agent):
    """Fire ``k`` uniformly random distinct cells every turn (no memory)."""

    name = "B1"

    def choose_salvo(self) -> list[int]:
        # k independent uniform keys: the k cells with the smallest keys form
        # a uniformly random k-subset of all cells (no duplicates possible).
        num_cells = self.tables.num_cells
        k = self.config.k
        if k >= num_cells:
            cells = np.arange(num_cells)
        else:
            keys = self.rng.random(num_cells)
            cells = np.argpartition(keys, k - 1)[:k]
        return [int(c) for c in np.sort(cells)]


# ---------------------------------------------------------------------------
# B2: Last-Known-Position
# ---------------------------------------------------------------------------
class LastKnownPositionAgent(Agent):
    """Sweep until first contact, then search expanding rings.

    Before contact the agent walks through a checkerboard sweep: all cells
    with ``(row + col) % 2 == 0`` in row-major order, then the remaining
    cells.  Two adjacent ship cells always have opposite parity, so every
    possible ship placement contains at least one sweep cell.

    Contact = a hit, a reveal, or any Mode-B radar report.  The "last known
    cells" (anchor) is, by priority: the two revealed cells, the cells hit by
    the salvo, or the radar-reported cell.  Whenever the anchor changes, the
    firing cursor resets to a ring pattern: anchor cells first, then all
    other cells ordered by Manhattan distance from the anchor (row-major
    inside a ring).  The pattern cycles if it is exhausted before the anchor
    changes again.
    """

    name = "B2"

    def __init__(
        self,
        config: Config,
        tables: TransitionTables,
        rng: np.random.Generator,
    ) -> None:
        super().__init__(config, tables, rng)
        n = tables.n
        even = [
            r * n + c
            for r in range(n)
            for c in range(n)
            if (r + c) % 2 == 0
        ]
        odd = [
            r * n + c
            for r in range(n)
            for c in range(n)
            if (r + c) % 2 == 1
        ]
        self.sweep_cells: list[int] = even + odd
        self.sweep_cursor: int = 0

        self.anchor: tuple[int, ...] | None = None
        self.ring_sequence: list[int] = []
        self.ring_cursor: int = 0

    @staticmethod
    def _take_cyclic(sequence: list[int], cursor: int, k: int) -> tuple[list[int], int]:
        """Take ``k`` consecutive cells from a cyclic list, returning new cursor."""
        chosen = []
        size = len(sequence)
        for _ in range(k):
            chosen.append(sequence[cursor])
            cursor = (cursor + 1) % size
        return chosen, cursor

    def _build_ring_sequence(self) -> None:
        """Order all cells by Manhattan distance from the current anchor."""
        assert self.anchor is not None
        dmin = self.tables.dist_matrix[:, list(self.anchor)].min(axis=1)
        # Distance 0 (the anchor cells) first, then expanding rings; ties by cell.
        order = sorted(range(self.tables.num_cells), key=lambda c: (int(dmin[c]), c))
        self.ring_sequence = order
        self.ring_cursor = 0

    def observe(self, obs: Observation) -> None:
        new_anchor: tuple[int, ...] | None = None
        if obs.reveal is not None:
            head = int(self.tables.head_cell[obs.reveal])
            tail = int(self.tables.tail_cell[obs.reveal])
            new_anchor = tuple(sorted((head, tail)))
        elif any(obs.hits):
            new_anchor = tuple(
                sorted(int(c) for c, h in zip(obs.salvo, obs.hits) if h)
            )
        elif obs.radar is not None:
            new_anchor = (int(obs.radar),)

        if new_anchor is not None and new_anchor != self.anchor:
            self.anchor = new_anchor
            self._build_ring_sequence()

    def choose_salvo(self) -> list[int]:
        k = self.config.k
        if self.anchor is None:
            chosen, self.sweep_cursor = self._take_cyclic(
                self.sweep_cells, self.sweep_cursor, k
            )
            return chosen
        chosen, self.ring_cursor = self._take_cyclic(
            self.ring_sequence, self.ring_cursor, k
        )
        return chosen


# ---------------------------------------------------------------------------
# Belief-tracking agents (P0, P1, P2, P3)
# ---------------------------------------------------------------------------
class BeliefAgent(Agent):
    """Maintains a Bayesian belief over the ``4*n^2`` hidden states.

    One round of the filter, executed in :meth:`observe` after the salvo:

    1. measurement update: misses zero states covering a missed cell, hits
       keep only states covering the hit cell, a reveal collapses to one state;
    2. prediction (skipped for P0): push the belief through the assumed enemy
       model's action probabilities, using the last three salvos (including
       the one just fired) as the enemy's memory;
    3. Mode B: multiply by the radar likelihood and renormalise.
    """

    uses_belief = True

    def __init__(
        self,
        config: Config,
        tables: TransitionTables,
        rng: np.random.Generator,
        variant: str,
    ) -> None:
        super().__init__(config, tables, rng)
        if variant not in BELIEF_AGENTS:
            raise ValueError(f"unknown belief variant {variant!r}")
        self.name = variant
        self.variant = variant
        self._belief = uniform_belief(tables)
        self._cover_f = tables.cover.astype(np.float64)
        # Recent salvos the ship has seen, most recent first (max 3).
        self.memory: list[list[int]] = []
        # P1 always uses the uniform-random model; P2/P3 use their assumed one.
        self.assumed_enemy: str | None
        if variant == "P0":
            self.assumed_enemy = None
        elif variant == "P1":
            self.assumed_enemy = "E0"
        else:
            self.assumed_enemy = config.effective_assumed_enemy
        self._uniform_probs: np.ndarray | None = None
        if variant == "P1":
            self._uniform_probs = uniform_action_probs(tables)
        self.tolerance: float | None = (
            float(config.p3_tolerance) if variant == "P3" else None
        )
        # Eagerly computed transition kernel for the salvo we just chose.
        # The enemy's memory after this salvo is already known before the
        # outcome, so the model matrix can be prepared in choose_salvo.
        self._pending_probs: np.ndarray | None = None
        self._pending_memory: tuple[tuple[int, ...], ...] | None = None

    # -- belief views --------------------------------------------------------
    @property
    def belief(self) -> np.ndarray:
        return self._belief

    @property
    def marginals(self) -> np.ndarray:
        """Per-cell probability of containing the head or the tail."""
        return self._belief @ self._cover_f

    @property
    def belief_entropy(self) -> float:
        return belief_entropy(self._belief)

    # -- decision ------------------------------------------------------------
    def choose_salvo(self) -> list[int]:
        scores = self.marginals
        self.entropy_history.append(belief_entropy(self._belief))
        cells = select_top_k(
            scores, self.config.k, self.rng, tolerance=self.tolerance
        )
        # Prepare the assumed-model transition kernel for the salvo we are
        # about to fire (the ship will act after seeing exactly this salvo).
        if self.assumed_enemy is not None:
            salvo = [int(c) for c in cells]
            memory = ([salvo] + self.memory)[:3]
            self._pending_probs = action_probabilities(
                self.tables, self.assumed_enemy, memory
            )
            self._pending_memory = tuple(
                tuple(int(c) for c in s) for s in memory
            )
        return cells

    # -- filtering -----------------------------------------------------------
    def predict_probs(self, memory: Sequence[Sequence[int]]) -> np.ndarray | None:
        """Action-probability matrix of the assumed enemy model (or None)."""
        if self.variant == "P0":
            return None
        if self.variant == "P1":
            assert self._uniform_probs is not None
            return self._uniform_probs
        assert self.assumed_enemy is not None
        return action_probabilities(self.tables, self.assumed_enemy, memory)

    def observe(self, obs: Observation) -> None:
        tables = self.tables
        salvo = [int(c) for c in obs.salvo]
        # Enemy memory after this salvo (the ship acts *after* seeing it).
        memory = ([salvo] + self.memory)[:3]

        # 1) hit/miss + reveal update on the pre-move state
        belief = update_belief_with_observation(
            self._belief, tables, salvo, obs.hits, obs.reveal
        )

        # 2) prediction step with the assumed movement model.  P2/P3 usually
        # find the kernel prepared in choose_salvo; otherwise compute it now.
        probs: np.ndarray | None
        memory_key = tuple(tuple(int(c) for c in s) for s in memory)
        if self._pending_memory == memory_key and self._pending_probs is not None:
            probs = self._pending_probs
        else:
            probs = self.predict_probs(memory)
        self._pending_probs = None
        self._pending_memory = None
        if probs is not None:
            belief = propagate_belief(belief, probs, tables)

        # 3) Mode B: reweight by the radar likelihood
        if obs.radar is not None:
            likelihood = radar_likelihood(
                tables, float(self.config.radar_p), int(obs.radar)
            )
            belief = normalise_or_uniform(belief * likelihood, tables)

        self._belief = normalise_or_uniform(belief, tables)
        self.memory = memory


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def parse_agent_spec(name: str) -> tuple[str, str | None]:
    """Split ``"P2@E1"`` into ``("P2", "E1")``; ``"P2"`` gives ``("P2", None)``."""
    base, sep, assumed = name.strip().partition("@")
    base = base.upper()
    assumed_part: str | None = assumed.strip().upper() if sep else None
    if assumed_part == "":
        assumed_part = None
    if base not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; choose from {AGENTS}")
    if assumed_part is not None and assumed_part not in ("E0", "E1", "E2"):
        raise ValueError(f"unknown assumed enemy {assumed_part!r}")
    return base, assumed_part


def make_agent(
    name: str,
    config: Config,
    tables: TransitionTables,
    rng: np.random.Generator,
) -> Agent:
    """Create an agent by name (``P2``, ``P2@E1``, ``B1``, ...)."""
    base, assumed = parse_agent_spec(name)
    effective_assumed = assumed if assumed is not None else config.assumed_enemy
    agent_config = config.with_(agent=base, assumed_enemy=effective_assumed)
    if base == "B1":
        return RandomSalvoAgent(agent_config, tables, rng)
    if base == "B2":
        return LastKnownPositionAgent(agent_config, tables, rng)
    return BeliefAgent(agent_config, tables, rng, variant=base)


def agent_display_name(config: Config) -> str:
    """Label such as ``P2`` or ``P2@E1`` for tables and plots."""
    if config.agent in BELIEF_AGENTS and config.assumed_enemy is not None:
        return f"{config.agent}@{config.assumed_enemy}"
    return config.agent


__all__ = [
    "Agent",
    "BeliefAgent",
    "LastKnownPositionAgent",
    "RandomSalvoAgent",
    "agent_display_name",
    "belief_entropy",
    "make_agent",
    "normalise_or_uniform",
    "parse_agent_spec",
    "select_top_k",
    "uniform_belief",
    "update_belief_with_observation",
]
