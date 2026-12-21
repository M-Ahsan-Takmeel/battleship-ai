"""Linear Programming agent (Weeks 5 & 11: zero-sum games and LP).

The agent solves a small zero-sum hide-and-seek game on every turn:

* **Row player (us):** choose a cell to fire at.
* **Column player (adversary):** choose the actual ship placement among the
  most probable states.

The payoff matrix is ``1`` when our cell covers the adversary's ship state and
``0`` otherwise.  The maximin mixed strategy is found by transforming the game
into a linear program and solving it with the simplex method
(:mod:`battleship.simplex`).  The agent then samples ``k`` cells from that
mixed strategy.
"""

from __future__ import annotations

import numpy as np

from .agent_base import (
    Agent,
    cell_marginals,
    normalise_or_uniform,
    top_k_cells,
    uniform_belief,
    update_belief_with_observation,
)
from .enemies import action_probabilities, propagate_belief
from .game import Observation
from .simplex import solve_zero_sum_game


class LPAgent(Agent):
    name = "LP"

    def __init__(self, config, tables, rng) -> None:
        super().__init__(config, tables, rng)
        self._belief = uniform_belief(tables)
        self.memory: list[list[int]] = []
        self.branch_cells = 6
        self.branch_states = 8
        self.last_value = 0.0
        self.last_strategy: list[float] = []

    @property
    def belief(self) -> np.ndarray:
        return self._belief

    @property
    def marginals(self) -> np.ndarray:
        return cell_marginals(self._belief, self.tables)

    @property
    def status_text(self) -> str:
        return (
            f"LP mixed strategy over {self.branch_cells} candidate cells × "
            f"{self.branch_states} states · game value {self.last_value:.2f}"
        )

    def _payoff_matrix(self, cells: list[int], states: list[int]) -> list[list[float]]:
        # payoff[row=cell][column=state] = 1 when the cell covers the ship state
        return [
            [1.0 if bool(self.tables.cover[s, c]) else 0.0 for s in states]
            for c in cells
        ]

    def choose_salvo(self) -> list[int]:
        # Candidate rows: most likely cells.
        cells = top_k_cells(self.marginals, max(self.branch_cells, self.config.k), self.rng)
        # Candidate columns: most likely hidden ship states (adversary).
        state_order = np.argsort(-self._belief)
        states = [int(s) for s in state_order if self._belief[s] > 0][: self.branch_states]
        if not states:
            return top_k_cells(self.marginals, self.config.k, self.rng)

        payoff = self._payoff_matrix(cells, states)
        strategy, value = solve_zero_sum_game(payoff)
        self.last_value = float(value)
        self.last_strategy = [float(v) for v in strategy]

        # Sample k distinct cells according to the optimal mixed strategy.
        probabilities = np.clip(np.asarray(strategy, dtype=np.float64), 0.0, None)
        if probabilities.sum() <= 0:
            probabilities = np.ones(len(cells), dtype=np.float64)
        probabilities = probabilities / probabilities.sum()
        count = min(self.config.k, len(cells))
        chosen_idx: list[int] = []
        remaining = list(range(len(cells)))
        while len(chosen_idx) < count and remaining:
            weights = np.array([probabilities[i] for i in remaining], dtype=np.float64)
            total = float(weights.sum())
            if total <= 0.0:
                weights = np.ones(len(remaining), dtype=np.float64)
                total = float(weights.sum())
            pick_pos = int(self.rng.choice(len(remaining), p=weights / total))
            chosen_idx.append(remaining.pop(pick_pos))
        return [cells[i] for i in chosen_idx]

    def observe(self, obs: Observation) -> None:
        salvo = [int(c) for c in obs.salvo]
        memory = ([salvo] + self.memory)[:3]
        belief = update_belief_with_observation(
            self._belief, self.tables, salvo, obs.hits, obs.reveal
        )
        probs = action_probabilities(self.tables, self.config.enemy, memory)
        belief = propagate_belief(belief, probs, self.tables)
        self._belief = normalise_or_uniform(belief, self.tables)
        self.memory = memory


__all__ = ["LPAgent"]
