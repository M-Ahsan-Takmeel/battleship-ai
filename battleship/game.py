"""Game engine: hidden ship state, salvo resolution, reveal and radar.

The engine is completely independent of any agent (let alone the GUI).  A
:class:`Game` is a passive environment: the caller supplies a salvo, and
:meth:`Game.play_turn` resolves the whole turn (shots, reveal, enemy move,
radar) and returns a :class:`TurnOutcome`.

Randomness
----------
Every game spawns five independent numpy generators from
``SeedSequence([seed, game_index])``:

=====  ==========================================================
index  purpose
=====  ==========================================================
0      initial ship state
1      enemy movement sampling
2      radar accuracy / neighbour draw (Mode B)
3      reveal coin flip (every salvo)
4      reserved for the AI agent (tie breaks, random salvos, ...)
=====  ==========================================================

Because the environment streams do not depend on how the agent consumes its
own stream, the same seed gives the same initial ship and the same enemy,
radar and reveal randomness for every agent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import Config
from .enemies import action_probabilities, sample_action, sample_radar_report
from .transitions import TransitionTables, get_tables

#: Indices into the tuple returned by :func:`spawn_rngs`.
STREAM_START = 0
STREAM_ENEMY = 1
STREAM_RADAR = 2
STREAM_REVEAL = 3
STREAM_AGENT = 4
NUM_RNG_STREAMS = 5


def spawn_rngs(seed: int, game_index: int = 0) -> tuple[np.random.Generator, ...]:
    """Create the five independent RNG streams of one game.

    Game ``game_index`` of an experiment with base ``seed`` uses
    ``SeedSequence([seed, game_index])``.  Every agent evaluated on game
    ``game_index`` receives the *same* five streams (the agent uses only the
    last one).
    """
    sequence = np.random.SeedSequence([int(seed), int(game_index)])
    children = sequence.spawn(NUM_RNG_STREAMS)
    return tuple(np.random.default_rng(child) for child in children)


@dataclass(frozen=True)
class TurnOutcome:
    """Everything that happened during one turn (also used for the GUI)."""

    turn: int  # 1-based turn number
    salvo: tuple[int, ...]  # cells fired at (length k)
    hits: tuple[bool, ...]  # hit/miss for each shell of the salvo
    damage: int  # number of hits (0, 1 or 2)
    hp_after: int  # remaining ship HP after the salvo
    sunk: bool  # ship reached 0 HP with this salvo
    reveal: int | None  # revealed hidden state (pre-move) or None
    state_before: int  # hidden state when the salvo landed
    moved: bool  # whether the ship executed an action
    action: int | None  # enemy action index (0 forward,1 left,2 right,3 back)
    state_after: int  # hidden state after the turn (== before if not moved)
    radar: int | None  # Mode-B radar report (head cell after move) or None


@dataclass(frozen=True)
class Observation:
    """What the AI (or human) learns after a turn.

    The salvo is included so that a belief agent can update its model of what
    the enemy saw without keeping extra state elsewhere.
    """

    salvo: tuple[int, ...]
    hits: tuple[bool, ...]
    reveal: int | None
    radar: int | None


class Game:
    """Headless battleship game with one evading 2-cell enemy ship."""

    def __init__(
        self,
        config: Config,
        rngs: tuple[np.random.Generator, ...] | None = None,
        seed: int | None = None,
        game_index: int = 0,
    ) -> None:
        self.config = config
        self.tables: TransitionTables = get_tables(config.n, config.allow_backward)
        if rngs is None:
            rngs = spawn_rngs(config.seed if seed is None else seed, game_index)
        if len(rngs) < 4:
            raise ValueError("need at least four RNG streams")
        self.rngs = tuple(rngs)
        self._start_rng, self._enemy_rng, self._radar_rng, self._reveal_rng = rngs[:4]

        # --- hidden state --------------------------------------------------
        valid_states = np.flatnonzero(self.tables.valid_state)
        start_idx = int(self._start_rng.integers(0, len(valid_states)))
        self.state: int = int(valid_states[start_idx])
        self.hp: int = config.ship_hp

        # --- public counters -----------------------------------------------
        self.turn: int = 0  # completed turns
        self.shells: int = 0  # shells fired (k per completed turn)
        self.done: bool = False
        self.outcome: str | None = None  # "sunk", "limit" or None

        # Enemy memory: most recent salvo first, at most three salvos.
        self.memory: list[list[int]] = []

    # -- read-only state helpers ---------------------------------------------
    @property
    def n(self) -> int:
        return self.config.n

    @property
    def head(self) -> int:
        """Current head cell index."""
        return int(self.tables.head_cell[self.state])

    @property
    def tail(self) -> int:
        """Current tail cell index."""
        return int(self.tables.tail_cell[self.state])

    @property
    def heading(self) -> int:
        """Current heading index (0=N, 1=E, 2=S, 3=W)."""
        return int(self.tables.heading[self.state])

    @property
    def sunk(self) -> bool:
        return self.outcome == "sunk"

    def render_cells(self, state: int | None = None) -> tuple[int, int]:
        """Head and tail cells of ``state`` (defaults to the current state)."""
        s = self.state if state is None else state
        return int(self.tables.head_cell[s]), int(self.tables.tail_cell[s])

    # -- main turn ------------------------------------------------------------
    def _validate_salvo(self, salvo: Sequence[int]) -> list[int]:
        cells = [int(c) for c in salvo]
        if len(cells) != self.config.k:
            raise ValueError(
                f"a salvo must contain exactly k={self.config.k} cells, "
                f"got {len(cells)}"
            )
        for c in cells:
            if not 0 <= c < self.tables.num_cells:
                raise ValueError(f"cell {c} is off the board")
        if len(set(cells)) != len(cells):
            raise ValueError("shells in a salvo must target distinct cells")
        return cells

    def play_turn(self, salvo: Sequence[int]) -> TurnOutcome:
        """Fire ``salvo`` and, if the ship survives, let it act and report."""
        if self.done:
            raise RuntimeError("game is already over")
        cfg = self.config
        tables = self.tables
        cells = self._validate_salvo(salvo)

        self.turn += 1
        self.shells += cfg.k

        state_before = self.state
        head = int(tables.head_cell[state_before])
        tail = int(tables.tail_cell[state_before])

        # 1) resolve the salvo against the ship's pre-move position
        hits = tuple(c == head or c == tail for c in cells)
        damage = int(sum(hits))
        self.hp = max(0, self.hp - damage)
        sunk = self.hp <= 0

        # 2) remember the salvo for the enemy's greedy distance rule
        self.memory = ([cells] + self.memory)[:3]

        # 3) rare reveal: independent coin flip, reveals the pre-move state
        reveal: int | None = None
        if self._reveal_rng.random() < cfg.reveal_p:
            reveal = state_before

        if sunk:
            self.done = True
            self.outcome = "sunk"
            return TurnOutcome(
                turn=self.turn,
                salvo=tuple(cells),
                hits=hits,
                damage=damage,
                hp_after=self.hp,
                sunk=True,
                reveal=reveal,
                state_before=state_before,
                moved=False,
                action=None,
                state_after=state_before,
                radar=None,
            )

        if self.turn >= cfg.max_turns:
            # Turn limit reached: game over, the ship does not need to move.
            self.done = True
            self.outcome = "limit"
            return TurnOutcome(
                turn=self.turn,
                salvo=tuple(cells),
                hits=hits,
                damage=damage,
                hp_after=self.hp,
                sunk=False,
                reveal=reveal,
                state_before=state_before,
                moved=False,
                action=None,
                state_after=state_before,
                radar=None,
            )

        # 4) ship action, sampled from the shared probability function
        # Only the current state's row is needed here (rows are identical to
        # the full table; a full table cached by the matched agent is reused).
        probs_row = action_probabilities(
            tables, cfg.enemy, self.memory, states=(self.state,)
        )[0]
        action = sample_action(probs_row, self._enemy_rng)
        next_state = int(tables.next_state[action, self.state])
        if next_state < 0:  # pragma: no cover - guarded invariant
            raise RuntimeError("sampled an illegal enemy action")
        self.state = next_state

        # 5) Mode-B radar report about the post-move head cell
        radar: int | None = None
        if cfg.mode == "B":
            radar = sample_radar_report(
                cfg.n, int(tables.head_cell[self.state]), cfg.radar_p, self._radar_rng
            )

        return TurnOutcome(
            turn=self.turn,
            salvo=tuple(cells),
            hits=hits,
            damage=damage,
            hp_after=self.hp,
            sunk=False,
            reveal=reveal,
            state_before=state_before,
            moved=True,
            action=int(action),
            state_after=self.state,
            radar=radar,
        )

    def make_observation(self, outcome: TurnOutcome) -> Observation:
        """Build the agent observation belonging to ``outcome``."""
        return Observation(
            salvo=outcome.salvo,
            hits=outcome.hits,
            reveal=outcome.reveal,
            radar=outcome.radar,
        )

    # -- summary --------------------------------------------------------------
    def summary(self) -> dict[str, object]:
        """Final/current summary dictionary (handy for console and GUI)."""
        return {
            "outcome": self.outcome,
            "sunk": self.sunk,
            "turns": self.turn,
            "shells": self.shells,
            "hp_left": self.hp,
            "done": self.done,
        }
