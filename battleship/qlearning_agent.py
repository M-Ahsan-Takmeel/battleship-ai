"""Q-Learning agent (Week 8: MDP and Reinforcement Learning).

The game is viewed as a Markov Decision Process:

* **State (abstracted):** whether we have seen a contact, whether the last
  salvo hit, a bucket of belief entropy, and how many turns passed since the
  last hit.
* **Actions (tactics):** 0 = fire most probable cells, 1 = fire around the
  last contact, 2 = parity sweep, 3 = random exploration.
* **Reward:** +3 per hit, -0.2 per miss, +1 for a reveal.
* **Policy:** epsilon-greedy tabular Q-learning.

A small Bayesian filter supplies the cell probabilities for the "greedy"
tactic; the Q-table learns when to use each tactic.  Run
``python -m battleship.qlearning_agent --train`` to train and save a table in
``results/q_table.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .agent_base import (
    Agent,
    belief_entropy,
    cell_marginals,
    hit_miss_cells,
    revealed_cells,
    top_k_cells,
    uniform_belief,
    update_belief_with_observation,
)
from .game import Observation

# Actions / tactics learned by the Q-table.
TACTICS = ("greedy", "ring", "sweep", "explore")

# Shared Q-tables so learning carries over across games in one process.
_SHARED_TABLES: dict[tuple[int, int, str], dict[tuple[Any, ...], list[float]]] = {}
_Q_PATH = Path(__file__).resolve().parent.parent / "results" / "q_table.json"


def _table_key(config) -> tuple[int, int, str]:
    return (config.n, config.k, config.enemy)


def _load_saved_table() -> None:
    if not _Q_PATH.exists():
        return
    try:
        raw = json.loads(_Q_PATH.read_text(encoding="utf-8"))
    except Exception:
        return
    for key_text, table in raw.items():
        try:
            n, k, enemy = key_text.split(":")
            key = (int(n), int(k), enemy)
        except Exception:
            continue
        parsed: dict[tuple[Any, ...], list[float]] = {}
        for state_text, values in table.items():
            parts = tuple(int(p) for p in state_text.split(","))
            parsed[parts] = [float(v) for v in values]
        _SHARED_TABLES[key] = parsed


def _q_table_for(config) -> dict[tuple[Any, ...], list[float]]:
    key = _table_key(config)
    if key not in _SHARED_TABLES:
        _SHARED_TABLES[key] = {}
        _load_saved_table()
    return _SHARED_TABLES[key]


class QLearningAgent(Agent):
    name = "QL"

    def __init__(self, config, tables, rng) -> None:
        super().__init__(config, tables, rng)
        self._belief = uniform_belief(tables)
        # Copy the starting table so each match is reproducible on its own
        # seed; training merges the learned table back explicitly.
        self.q = {state: list(values) for state, values in _q_table_for(config).items()}
        self.alpha = 0.2
        self.gamma = 0.9
        self.epsilon = 0.10
        self.anchor: tuple[int, ...] | None = None
        self.shot_cells: set[int] = set()
        self.turns_since_hit = 3
        self.last_hit = 0
        self.prev_state: tuple[Any, ...] | None = None
        self.prev_action: int | None = None
        self.last_action = 0
        self.n = tables.n
        even = [r * tables.n + c for r in range(tables.n) for c in range(tables.n) if (r + c) % 2 == 0]
        odd = [r * tables.n + c for r in range(tables.n) for c in range(tables.n) if (r + c) % 2 == 1]
        self.sweep = even + odd
        self.sweep_cursor = 0

    @property
    def belief(self) -> np.ndarray:
        return self._belief

    @property
    def marginals(self) -> np.ndarray:
        return cell_marginals(self._belief, self.tables)

    @property
    def belief_entropy_value(self) -> float:
        return belief_entropy(self._belief)

    @property
    def status_text(self) -> str:
        return (
            f"Q-learning ε={self.epsilon:.2f} · tactic {TACTICS[self.last_action]} · "
            f"states learned {len(self.q)}"
        )

    def _state(self) -> tuple[Any, ...]:
        entropy = self.belief_entropy_value
        entropy_bucket = 0 if entropy < 3.0 else (1 if entropy < 6.0 else 2)
        has_anchor = 1 if self.anchor is not None else 0
        since_bucket = 0 if self.turns_since_hit == 0 else (1 if self.turns_since_hit <= 2 else 2)
        return (has_anchor, self.last_hit, entropy_bucket, since_bucket)

    def _salvo_for(self, action: int) -> list[int]:
        k = self.config.k
        if action == 0:  # greedy: highest marginal cells
            return top_k_cells(self.marginals, k, self.rng)
        if action == 1 and self.anchor:  # ring around last contact
            dist = self.tables.dist_matrix[:, list(self.anchor)].min(axis=1)
            order = sorted(range(self.tables.num_cells), key=lambda c: (int(dist[c]), c))
            unshot = [c for c in order if c not in self.shot_cells] or order
            chosen = unshot[:k]
            if len(chosen) == k:
                return chosen
            # Fill the rest from the belief marginals, excluding cells already
            # chosen so a salvo never repeats a cell.
            scores = self.marginals.copy()
            for cell in chosen:
                scores[cell] = -np.inf
            fill = top_k_cells(scores, k - len(chosen), self.rng)
            return chosen + fill
        if action == 2:  # parity sweep
            chosen = []
            for _ in range(self.tables.num_cells):
                cell = self.sweep[self.sweep_cursor % len(self.sweep)]
                self.sweep_cursor = (self.sweep_cursor + 1) % len(self.sweep)
                if cell not in chosen:
                    chosen.append(cell)
                if len(chosen) == k:
                    break
            return chosen
        # Random exploration.
        return [int(c) for c in self.rng.choice(self.tables.num_cells, k, replace=False)]

    def choose_salvo(self) -> list[int]:
        state = self._state()
        values = self.q.get(state)
        if values is None:
            values = [0.0] * len(TACTICS)
            self.q[state] = values
        if self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, len(TACTICS)))
        else:
            # Random tie-breaking among equal Q-values.
            best = max(values)
            ties = [i for i, v in enumerate(values) if abs(v - best) < 1e-9]
            action = int(ties[int(self.rng.integers(0, len(ties)))])
        self.prev_state = state
        self.prev_action = action
        self.last_action = action
        salvo = self._salvo_for(action)
        self.shot_cells.update(salvo)
        return salvo

    def observe(self, obs: Observation) -> None:
        hits, misses = hit_miss_cells(obs)
        reward = 3.0 * len(hits) - 0.2 * len(misses) + (1.0 if obs.reveal is not None else 0.0)
        self._belief = update_belief_with_observation(
            self._belief, self.tables, obs.salvo, obs.hits, obs.reveal
        )
        # Update contact memory.
        if obs.reveal is not None:
            self.anchor = tuple(revealed_cells(self.tables, obs.reveal))
        elif hits:
            self.anchor = tuple(hits)
        if hits:
            self.last_hit = 1
            self.turns_since_hit = 0
        else:
            self.last_hit = 0
            self.turns_since_hit += 1

        # Q-learning update: Q(s,a) <- Q(s,a) + alpha * (r + gamma*max Q(s') - Q(s,a))
        if self.prev_state is not None and self.prev_action is not None:
            next_state = self._state()
            next_values = self.q.get(next_state)
            if next_values is None:
                next_values = [0.0] * len(TACTICS)
                self.q[next_state] = next_values
            old = self.q[self.prev_state][self.prev_action]
            target = reward + self.gamma * max(next_values)
            self.q[self.prev_state][self.prev_action] = old + self.alpha * (target - old)
        self.epsilon = max(0.02, self.epsilon * 0.995)


def save_q_table(path: Path | None = None) -> Path:
    """Write the shared Q-tables to JSON for reuse by the GUI/experiments."""
    target = path or _Q_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict[str, list[float]]] = {}
    for (n, k, enemy), table in _SHARED_TABLES.items():
        key = f"{n}:{k}:{enemy}"
        out[key] = {",".join(str(int(p)) for p in state): [round(float(v), 4) for v in vals] for state, vals in table.items()}
    target.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return target


def train(games: int = 300, enemy: str = "E1", n: int = 10, k: int = 3) -> Path:
    """Train the Q-table on seeded games and save it to results/."""
    from .config import Config
    from .match import Match

    config = Config(n=n, k=k, agent="QL", enemy=enemy, mode="A", seed=12345)
    for index in range(games):
        match = Match(config, seed=config.seed, game_index=index)
        while not match.done:
            match.step()
        agent = match.agent
        if isinstance(agent, QLearningAgent):
            # Carry the learned Q-values into the next training game.
            _SHARED_TABLES[_table_key(config)] = {
                state: list(values) for state, values in agent.q.items()
            }
    path = save_q_table()
    print(f"Trained Q-learning table on {games} games and saved {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Q-learning agent.")
    parser.add_argument("--train", action="store_true", help="run training games")
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--enemy", choices=("E0", "E1", "E2"), default="E1")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.train:
        train(args.games, args.enemy, args.n, args.k)


if __name__ == "__main__":
    main()


__all__ = ["QLearningAgent", "TACTICS", "main", "save_q_table", "train"]
