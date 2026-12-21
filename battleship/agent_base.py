"""Shared base class and small helpers for every firing agent.

The project exposes exactly nine agents, each named after a course topic:

``SEARCH``  uninformed / informed search (BFS, DFS, UCS, A*)
``GAME``    game theory (minimax, expectiminimax, alpha-beta pruning)
``LP``      linear programming (mixed strategy in a zero-sum game)
``BAYES``   Bayesian network filtering (no motion prediction)
``HMM``     hidden Markov model forward filtering (with motion prediction)
``QL``      Markov decision process + tabular Q-learning
``CSP``     constraint satisfaction (AC-3, MRV, LCV)
``LOGIC``   propositional logic knowledge base (FOL documented)
``GA``      genetic algorithm evolving a cell-scoring heuristic

All agents follow the same tiny protocol:

* ``choose_salvo() -> list[int]`` returns ``k`` distinct cell indices.
* ``observe(obs)`` absorbs the outcome of the turn.

The helpers below are deliberately short and commented so the algorithms are
easy to read and explain.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import Config
from .game import Observation
from .transitions import TransitionTables


# ---------------------------------------------------------------------------
# Belief helpers (used directly by BAYES and HMM)
# ---------------------------------------------------------------------------
def uniform_belief(tables: TransitionTables) -> np.ndarray:
    """Uniform distribution over all valid hidden states."""
    belief = tables.valid_state.astype(np.float64)
    return belief / belief.sum()


def normalise_or_uniform(belief: np.ndarray, tables: TransitionTables) -> np.ndarray:
    """Normalise a non-negative belief vector; reset to uniform if all zero."""
    total = float(belief.sum())
    if total > 0.0:
        return belief / total
    return uniform_belief(tables)


def belief_entropy(belief: np.ndarray) -> float:
    """Shannon entropy in bits (0 = certain, log2(S) = uniform)."""
    p = belief[belief > 0.0]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def update_belief_with_observation(
    belief: np.ndarray,
    tables: TransitionTables,
    salvo: Sequence[int],
    hits: Sequence[bool],
    reveal: int | None,
) -> np.ndarray:
    """Bayes / logical measurement update on the pre-move hidden state.

    * A miss removes every state covering the missed cell.
    * A hit keeps only states covering every hit cell.
    * A reveal collapses the belief onto the single revealed state.
    * The result is normalised; if nothing remains it resets to uniform.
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
        allowed &= ~tables.cover[:, miss_cells].any(axis=1)
    if hit_cells:
        allowed &= tables.cover[:, hit_cells].all(axis=1)
    return normalise_or_uniform(np.where(allowed, belief, 0.0), tables)


def cell_marginals(belief: np.ndarray, tables: TransitionTables) -> np.ndarray:
    """Probability that each cell contains the head or the tail."""
    return belief @ tables.cover.astype(np.float64)


def top_k_cells(scores: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """Pick the ``k`` distinct cells with the highest scores.

    Exact ties are broken uniformly at random, so equal-probability cells are
    treated fairly.
    """
    work = np.array(scores, dtype=np.float64, copy=True)
    available = np.ones(len(work), dtype=bool)
    chosen: list[int] = []
    for _ in range(min(int(k), len(work))):
        scores_left = work[available]
        best = scores_left.max()
        if np.isfinite(best):
            candidates = np.flatnonzero(available & (work == best))
        else:
            # Late in a game there may be fewer than k unshot cells left.
            # Every remaining score is -inf, so fall back to any unchosen cell.
            candidates = np.flatnonzero(available)
        pick = int(candidates[int(rng.integers(0, len(candidates)))])
        chosen.append(pick)
        available[pick] = False
        work[pick] = -np.inf
    return chosen


# ---------------------------------------------------------------------------
# Agent base class
# ---------------------------------------------------------------------------
class Agent:
    """Common interface for all nine agents."""

    name = "AGENT"
    uses_belief = False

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
        raise NotImplementedError

    def observe(self, obs: Observation) -> None:
        """Absorb this turn's outcome (default: nothing to remember)."""

    @property
    def belief(self) -> np.ndarray | None:
        """Current belief over hidden states, or ``None`` if not tracked."""
        return None

    @property
    def marginals(self) -> np.ndarray | None:
        """Probability that each cell contains the ship, or ``None``."""
        return None

    @property
    def belief_entropy(self) -> float | None:
        return None

    @property
    def status_text(self) -> str:
        """One-line live explanation shown in the GUI mission panel."""
        return ""


def hit_miss_cells(obs: Observation) -> tuple[list[int], list[int]]:
    """Return ``(hit_cells, miss_cells)`` for one observation."""
    hits = [int(c) for c, h in zip(obs.salvo, obs.hits) if h]
    misses = [int(c) for c, h in zip(obs.salvo, obs.hits) if not h]
    return hits, misses


def revealed_cells(tables: TransitionTables, reveal: int | None) -> list[int]:
    """Head and tail cells of a revealed state, or an empty list."""
    if reveal is None:
        return []
    return [int(tables.head_cell[reveal]), int(tables.tail_cell[reveal])]


__all__ = [
    "Agent",
    "belief_entropy",
    "cell_marginals",
    "hit_miss_cells",
    "normalise_or_uniform",
    "revealed_cells",
    "top_k_cells",
    "uniform_belief",
    "update_belief_with_observation",
]
