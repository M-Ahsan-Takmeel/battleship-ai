"""Coordinator tying a :class:`~battleship.game.Game` to an agent.

:class:`Match` is the single entry point used by the experiment runner, the
console demo and the GUI.  It owns the RNG streams, creates the game and the
agent from the same :class:`~battleship.config.Config`, times decisions and
keeps the turn history needed for plots and status panels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .agents import make_agent, parse_agent_spec
from .config import BELIEF_AGENTS, Config, agent_label
from .game import STREAM_AGENT, Game, TurnOutcome, spawn_rngs


@dataclass
class GameResult:
    """Compact per-game record returned by :func:`play_game`."""

    sunk: bool
    turns: int
    shells: int
    hp_left: int
    decision_time: float  # total agent decision time for the game (seconds)
    entropies: list[float]  # belief entropy at each decision (empty for baselines)


def effective_agent_label(config: Config, agent_name: str | None = None) -> str:
    """Label of the agent that ``config``/``agent_name`` describes."""
    name = config.agent if agent_name is None else agent_name
    base, assumed = parse_agent_spec(name)
    if assumed is None:
        assumed = config.assumed_enemy
    if base in BELIEF_AGENTS:
        return agent_label(base, assumed, config.enemy)
    return base


class Match:
    """One game plus its agent, steppable turn by turn (GUI-friendly)."""

    def __init__(
        self,
        config: Config,
        seed: int | None = None,
        game_index: int = 0,
        agent_name: str | None = None,
        human: bool = False,
    ) -> None:
        self.config = config
        self.seed = config.seed if seed is None else int(seed)
        self.game_index = int(game_index)
        # Five independent streams: start, enemy, radar, reveal, agent.
        self.rngs = spawn_rngs(self.seed, self.game_index)
        self.game = Game(config, rngs=self.rngs[:4])
        self.tables = self.game.tables
        self.human = human
        if human:
            self.agent = None
            self.agent_label = "Human"
        else:
            chosen_name = config.agent if agent_name is None else agent_name
            self.agent = make_agent(
                chosen_name, config, self.tables, self.rngs[STREAM_AGENT]
            )
            self.agent_label = effective_agent_label(config, chosen_name)

        self.history: list[TurnOutcome] = []
        self.decision_times: list[float] = []  # seconds, one per turn
        self.last_decision_time: float = 0.0

    # -- convenience properties ------------------------------------------------
    @property
    def turns(self) -> int:
        return self.game.turn

    @property
    def shells(self) -> int:
        return self.game.shells

    @property
    def done(self) -> bool:
        return self.game.done

    @property
    def sunk(self) -> bool:
        return self.game.sunk

    @property
    def entropy_history(self) -> list[float]:
        """Belief entropy at every decision of the game (empty for baselines)."""
        if self.agent is not None and self.agent.uses_belief:
            return list(self.agent.entropy_history)
        return []

    # -- one turn ------------------------------------------------------------
    def step(self, salvo: list[int] | None = None) -> TurnOutcome:
        """Play one complete turn.

        For agent matches ``salvo`` must be ``None`` and the agent chooses.
        For human matches the caller supplies ``salvo``.
        Decision time = time to choose the salvo + time to absorb the
        resulting observation (Bayesian update for belief agents).
        """
        if self.game.done:
            raise RuntimeError("game is already over")
        if self.agent is None:
            if salvo is None:
                raise ValueError("human-controlled match requires an explicit salvo")
            chosen = [int(c) for c in salvo]
            choose_time = 0.0
        else:
            if salvo is not None:
                raise ValueError("agent-controlled match chooses its own salvo")
            t0 = time.perf_counter()
            chosen = self.agent.choose_salvo()
            choose_time = time.perf_counter() - t0

        outcome = self.game.play_turn(chosen)

        observe_time = 0.0
        if self.agent is not None:
            obs = self.game.make_observation(outcome)
            t1 = time.perf_counter()
            self.agent.observe(obs)
            observe_time = time.perf_counter() - t1

        elapsed = choose_time + observe_time
        self.decision_times.append(elapsed)
        self.last_decision_time = elapsed
        self.history.append(outcome)
        return outcome

    # -- summaries ---------------------------------------------------------------
    def result_summary(self) -> str:
        """One-line win/loss summary for GUI and console."""
        g = self.game
        if not g.done:
            return (
                f"Turn {g.turn}/{self.config.max_turns} - {g.shells} shells, "
                f"ship HP {g.hp}/{self.config.ship_hp}"
            )
        if g.sunk:
            return (
                f"WIN: ship sunk on turn {g.turn} after {g.shells} shells "
                f"(HP 0/{self.config.ship_hp})."
            )
        return (
            f"LOSS: ship escaped after {g.turn} turns / {g.shells} shells "
            f"(HP left {g.hp}/{self.config.ship_hp})."
        )


def play_game(
    config: Config,
    seed: int | None = None,
    game_index: int = 0,
    agent_name: str | None = None,
) -> GameResult:
    """Run one headless game to completion and return its record."""
    match = Match(config, seed=seed, game_index=game_index, agent_name=agent_name)
    while not match.done:
        match.step()
    g = match.game
    return GameResult(
        sunk=g.sunk,
        turns=g.turn,
        shells=g.shells,
        hp_left=g.hp,
        decision_time=float(sum(match.decision_times)),
        entropies=match.entropy_history,
    )


__all__ = [
    "GameResult",
    "Match",
    "effective_agent_label",
    "play_game",
]
