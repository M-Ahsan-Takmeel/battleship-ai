"""Game Theory agent (Weeks 4-5: Minimax, Expectiminimax, Alpha-Beta).

The agent keeps a probability distribution over ship states (so it knows which
cells and states matter) and evaluates candidate shots with a small depth-2
game tree:

* **MAX** (us) chooses a candidate cell.
* **MIN** (the enemy) chooses one of its legal movement actions to minimise
  the value of our next shot.
* Leaf value = immediate expected hit probability + discount * best next
  expected hit probability after that enemy action.

Methods:
* ``minimax`` — no pruning, enemy chooses the worst action.
* ``expectiminimax`` — enemy actions and the reveal coin flip are chance
  nodes weighted by probability.
* ``alphabeta`` — minimax with alpha-beta pruning of MIN branches.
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


class GameTheoryAgent(Agent):
    name = "GAME"

    def __init__(self, config, tables, rng) -> None:
        super().__init__(config, tables, rng)
        self.method = config.effective_method or "alphabeta"
        self._belief = uniform_belief(tables)
        self.memory: list[list[int]] = []
        self.branch_cells = 8
        self.gamma = 0.8
        self.pruned = 0
        self.last_value = 0.0

    @property
    def belief(self) -> np.ndarray:
        return self._belief

    @property
    def marginals(self) -> np.ndarray:
        return cell_marginals(self._belief, self.tables)

    @property
    def status_text(self) -> str:
        return (
            f"Game tree: MAX shot → MIN enemy action (depth 2) · "
            f"method {self.method} · value {self.last_value:.2f}"
        )

    def _action_weights(self) -> dict[int, float]:
        """Probability of each enemy action under the current belief."""
        probs = action_probabilities(
            self.tables, self.config.enemy, self.memory
        )
        weights: dict[int, float] = {}
        for action in self.tables.possible_actions:
            w = float(np.dot(self._belief, probs[:, action]))
            if w > 0.0:
                weights[action] = w
        return weights

    def _next_belief(self, action: int) -> np.ndarray | None:
        """Push belief through one deterministic enemy action."""
        ns = self.tables.next_state[action]
        mask = (ns >= 0) & self.tables.valid_state
        if not bool(mask.any()):
            return None
        out = np.bincount(
            ns[mask], weights=self._belief[mask], minlength=self.tables.num_states
        )
        return normalise_or_uniform(out, self.tables)

    def _future_value(self, action: int) -> float:
        nxt = self._next_belief(action)
        if nxt is None:
            return 0.0
        return float(cell_marginals(nxt, self.tables).max())

    def _immediate(self, cell: int) -> float:
        cover = self.tables.cover[:, cell]
        return float(np.dot(self._belief, cover))

    def _minimax(self, cells: list[int], actions: list[int]) -> list[float]:
        values = []
        for cell in cells:
            immediate = self._immediate(cell)
            worst_future = min(self._future_value(a) for a in actions)
            values.append(immediate + self.gamma * worst_future)
        return values

    def _expectiminimax(self, cells: list[int], actions: list[int]) -> list[float]:
        weights = self._action_weights()
        total = sum(weights.values()) or 1.0
        values = []
        reveal_bonus = 0.85  # reveal almost identifies the ship for the next shot
        for cell in cells:
            immediate = self._immediate(cell)
            chance_future = 0.0
            for action in actions:
                w = weights.get(action, 0.0) / total
                chance_future += w * self._future_value(action)
            chance_future = (
                (1.0 - self.config.reveal_p) * chance_future
                + self.config.reveal_p * reveal_bonus
            )
            values.append(immediate + self.gamma * chance_future)
        return values

    def _alphabeta(self, cells: list[int], actions: list[int]) -> list[float]:
        values: list[float] = []
        alpha = -float("inf")
        self.pruned = 0
        for cell in cells:
            immediate = self._immediate(cell)
            worst = float("inf")
            for action in actions:
                leaf = immediate + self.gamma * self._future_value(action)
                if leaf < worst:
                    worst = leaf
                # MIN node: stop if this branch is already no better than
                # the best MAX option found so far.
                if worst <= alpha:
                    self.pruned += 1
                    break
            values.append(worst)
            if worst > alpha:
                alpha = worst
        return values

    def choose_salvo(self) -> list[int]:
        marginals = self.marginals
        cells = top_k_cells(marginals, self.branch_cells, self.rng)
        actions = list(self.tables.possible_actions)
        if self.method == "minimax":
            values = self._minimax(cells, actions)
        elif self.method == "expectiminimax":
            values = self._expectiminimax(cells, actions)
        else:
            values = self._alphabeta(cells, actions)
        order = sorted(range(len(cells)), key=lambda i: values[i], reverse=True)
        chosen = [cells[i] for i in order[: self.config.k]]
        if chosen:
            self.last_value = max(values)
        return chosen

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


__all__ = ["GameTheoryAgent"]
