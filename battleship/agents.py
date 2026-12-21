"""Firing-agent registry: exactly nine syllabus-aligned agents.

Each agent lives in its own short module with textbook-style comments and the
same tiny protocol (``choose_salvo()`` and ``observe(obs)``):

========  ==========================================================  =====================
name      algorithm / course topic                                   module
========  ==========================================================  =====================
SEARCH    BFS / DFS / UCS / A* (search)                             search_agent.py
GAME      Minimax / Expectiminimax / Alpha-Beta (game theory)        game_theory_agent.py
LP        Mixed strategy via simplex (linear programming)            lp_agent.py / simplex.py
BAYES     Bayesian-network belief filter (no motion prediction)      bayes_agent.py
HMM       HMM forward step with motion model                         hmm_agent.py
QL        Tabular Q-learning over tactics (MDP / RL)                 qlearning_agent.py
CSP       AC-3 + MRV + LCV backtracking (constraints)               csp_agent.py
LOGIC     Propositional KB + DPLL SAT (logic, FOL documented)        logic_agent.py
GA        Evolved cell-scoring heuristic (genetic algorithm)         ga_agent.py
========  ==========================================================  =====================
"""

from __future__ import annotations

import numpy as np

from .agent_base import (
    Agent,
    belief_entropy,
    cell_marginals,
    hit_miss_cells,
    normalise_or_uniform,
    revealed_cells,
    top_k_cells,
    uniform_belief,
    update_belief_with_observation,
)
from .bayes_agent import BayesFilterAgent
from .config import AGENTS, BELIEF_AGENTS, Config, agent_label
from .csp_agent import CSPAgent
from .ga_agent import GAAgent
from .game_theory_agent import GameTheoryAgent
from .hmm_agent import HMMForwardAgent
from .logic_agent import LogicAgent
from .lp_agent import LPAgent
from .qlearning_agent import QLearningAgent
from .search_agent import SearchAgent
from .transitions import TransitionTables


def parse_agent_spec(name: str) -> tuple[str, str | None]:
    """Split ``"HMM@E1"`` into ``("HMM", "E1")``; ``"HMM"`` gives ``("HMM", None)``."""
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
    """Create one of the nine agents by name (e.g. ``HMM``, ``HMM@E1``)."""
    base, assumed = parse_agent_spec(name)
    effective_assumed = assumed if assumed is not None else config.assumed_enemy
    agent_config = config.with_(agent=base, assumed_enemy=effective_assumed)

    if base == "SEARCH":
        return SearchAgent(agent_config, tables, rng)
    if base == "GAME":
        return GameTheoryAgent(agent_config, tables, rng)
    if base == "LP":
        return LPAgent(agent_config, tables, rng)
    if base == "BAYES":
        return BayesFilterAgent(agent_config, tables, rng)
    if base == "HMM":
        return HMMForwardAgent(
            agent_config, tables, rng,
            assumed_enemy=agent_config.effective_assumed_enemy,
        )
    if base == "QL":
        return QLearningAgent(agent_config, tables, rng)
    if base == "CSP":
        return CSPAgent(agent_config, tables, rng)
    if base == "LOGIC":
        return LogicAgent(agent_config, tables, rng)
    if base == "GA":
        return GAAgent(agent_config, tables, rng)
    raise ValueError(f"unknown agent {name!r}; choose from {AGENTS}")  # pragma: no cover


def agent_display_name(config: Config) -> str:
    """Label such as ``HMM`` or ``HMM@E1`` for tables and plots."""
    if config.agent == "HMM" and config.assumed_enemy is not None:
        return agent_label(config.agent, config.assumed_enemy, config.enemy)
    return config.agent


__all__ = [
    "Agent",
    "BayesFilterAgent",
    "CSPAgent",
    "GAAgent",
    "GameTheoryAgent",
    "HMMForwardAgent",
    "LogicAgent",
    "LPAgent",
    "QLearningAgent",
    "SearchAgent",
    "agent_display_name",
    "belief_entropy",
    "cell_marginals",
    "hit_miss_cells",
    "make_agent",
    "normalise_or_uniform",
    "parse_agent_spec",
    "revealed_cells",
    "top_k_cells",
    "uniform_belief",
    "update_belief_with_observation",
]
