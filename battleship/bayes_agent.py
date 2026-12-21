"""Bayes Filter agent (Week 6: Probability and Bayesian Networks).

The agent stores one probability for each hidden ship state
``s = (head cell, heading)``.  On every turn it:

1. fires at the ``k`` cells with the highest marginal probability of
   containing part of the ship;
2. updates the belief with Bayes' rule from hit/miss flags and reveals.

There is **no prediction step**: the ship is assumed to stay where it was.
This makes the agent a clean demonstration of Bayesian-network style belief
updating on its own.
"""

from __future__ import annotations

import numpy as np

from .agent_base import (
    Agent,
    belief_entropy,
    cell_marginals,
    top_k_cells,
    uniform_belief,
    update_belief_with_observation,
)
from .game import Observation


class BayesFilterAgent(Agent):
    name = "BAYES"
    uses_belief = True

    def __init__(self, config, tables, rng) -> None:
        super().__init__(config, tables, rng)
        self._belief = uniform_belief(tables)

    @property
    def belief(self) -> np.ndarray:
        return self._belief

    @property
    def marginals(self) -> np.ndarray:
        return cell_marginals(self._belief, self.tables)

    @property
    def belief_entropy(self) -> float:
        return belief_entropy(self._belief)

    @property
    def status_text(self) -> str:
        return (
            f"Bayes update only · entropy {self.belief_entropy:.2f} bits · "
            f"max cell {float(self.marginals.max()):.2f}"
        )

    def choose_salvo(self) -> list[int]:
        # Record entropy at decision time for plots and the GUI.
        self.entropy_history.append(belief_entropy(self._belief))
        return top_k_cells(self.marginals, self.config.k, self.rng)

    def observe(self, obs: Observation) -> None:
        # Measurement update only — no motion prediction.
        self._belief = update_belief_with_observation(
            self._belief,
            self.tables,
            obs.salvo,
            obs.hits,
            obs.reveal,
        )


__all__ = ["BayesFilterAgent"]
