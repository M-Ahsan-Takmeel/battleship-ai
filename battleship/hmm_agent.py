"""HMM Forward agent (Week 7: Hidden Markov Models, forward algorithm).

This is the Bayes filter plus the **prediction (forward) step** of an HMM:

1. **Measurement update** on the pre-move state using hits, misses and reveal.
2. **Prediction**: push the belief through the enemy movement model:
   ``new[s'] = sum_s belief[s] * sum_a P(a | s) * [next(s, a) = s']``.
3. **Mode B radar** (optional): multiply by the radar likelihood.

The same ``action_probabilities`` function is used by the real enemy and by
this agent, so the matched model is exact.
"""

from __future__ import annotations

import numpy as np

from .agent_base import (
    Agent,
    belief_entropy,
    cell_marginals,
    normalise_or_uniform,
    top_k_cells,
    uniform_belief,
    update_belief_with_observation,
)
from .enemies import action_probabilities, propagate_belief, radar_likelihood
from .game import Observation


class HMMForwardAgent(Agent):
    name = "HMM"
    uses_belief = True

    def __init__(self, config, tables, rng, assumed_enemy: str | None = None) -> None:
        super().__init__(config, tables, rng)
        self._belief = uniform_belief(tables)
        # Recent salvos the ship has seen, most recent first (max 3).
        self.memory: list[list[int]] = []
        self.assumed_enemy = (
            assumed_enemy if assumed_enemy is not None else config.effective_assumed_enemy
        )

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
            f"HMM forward step with {self.assumed_enemy} model · "
            f"entropy {self.belief_entropy:.2f} bits · "
            f"max cell {float(self.marginals.max()):.2f}"
        )

    def choose_salvo(self) -> list[int]:
        self.entropy_history.append(belief_entropy(self._belief))
        return top_k_cells(self.marginals, self.config.k, self.rng)

    def observe(self, obs: Observation) -> None:
        salvo = [int(c) for c in obs.salvo]
        # The enemy acts after seeing this salvo.
        memory = ([salvo] + self.memory)[:3]

        # Step 1: measurement update on the pre-move position.
        belief = update_belief_with_observation(
            self._belief, self.tables, salvo, obs.hits, obs.reveal
        )

        # Step 2: HMM forward prediction through the movement model.
        probs = action_probabilities(
            self.tables, self.assumed_enemy, memory
        )
        belief = propagate_belief(belief, probs, self.tables)

        # Step 3: optional Mode-B radar likelihood.
        if obs.radar is not None:
            likelihood = radar_likelihood(
                self.tables, float(self.config.radar_p), int(obs.radar)
            )
            belief = normalise_or_uniform(belief * likelihood, self.tables)

        self._belief = normalise_or_uniform(belief, self.tables)
        self.memory = memory


__all__ = ["HMMForwardAgent"]
