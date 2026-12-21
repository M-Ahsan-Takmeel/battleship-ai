"""Console demo: play one full game with text turn-by-turn output.

Example
-------
``python -m battleship.play --agent HMM --enemy E1 --mode A --seed 3``

Add ``--show-ship`` to display the hidden ship's current head/tail cells and
heading after every turn.  The module contains no game logic: it builds a
:class:`~battleship.config.Config`, creates a :class:`~battleship.match.Match`
and prints what happens.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence, TextIO

from .config import (
    AGENTS,
    DEFAULT_REVEAL_P,
    ENEMIES,
    Config,
    parse_probability,
)
from .game import TurnOutcome
from .match import Match

HEADING_NAMES = ("N", "E", "S", "W")


def render_board(
    n: int,
    outcomes: Sequence[TurnOutcome],
    ship_cells: tuple[int, int] | None = None,
) -> str:
    """Render the n x n board as text rows.

    Symbols: ``.`` unshot, ``o`` miss, ``X`` hit.  When ``ship_cells`` is
    given, the current head and tail cells are shown as ``H`` and ``T``
    (still ``X`` if they are covered by a hit mark).
    """
    marks: dict[int, str] = {}
    for outcome in outcomes:
        for cell, hit in zip(outcome.salvo, outcome.hits):
            if hit or cell not in marks or marks[cell] != "X":
                marks[int(cell)] = "X" if hit else "o"
    if ship_cells is not None:
        head, tail = ship_cells
        if marks.get(head) != "X":
            marks[head] = "H"
        if marks.get(tail) != "X":
            marks[tail] = "T"
    lines = ["    " + " ".join(f"{c:2d}" for c in range(n))]
    for row in range(n):
        cells = []
        for col in range(n):
            cell = row * n + col
            cells.append(f" {marks.get(cell, '.')}")
        lines.append(f"{row:2d} " + " ".join(cells))
    return "\n".join(lines)


def format_turn_line(match: Match, outcome: TurnOutcome) -> str:
    """One compact line describing a turn's observation."""
    parts = [
        f"Turn {outcome.turn:2d}",
        f"salvo=[{','.join(str(c) for c in outcome.salvo)}]",
        "hits=" + "".join("X" if h else "." for h in outcome.hits),
        f"dmg={outcome.damage}",
        f"HP={outcome.hp_after}/{match.config.ship_hp}",
    ]
    if outcome.reveal is not None:
        head, tail = match.game.render_cells(outcome.reveal)
        parts.append(f"REVEAL(pre-move head={head},tail={tail})")
    if outcome.radar is not None:
        parts.append(f"radar={outcome.radar}")
    if outcome.action is not None:
        action_names = ("forward", "left", "right", "backward")
        parts.append(f"enemy={action_names[outcome.action]}")
    return " | ".join(parts)


def run_console(
    config: Config,
    show_ship: bool = False,
    out: TextIO | None = None,
) -> Match:
    """Play one game to completion, printing boards and a final summary."""
    stream = sys.stdout if out is None else out
    match = Match(config)
    print("=" * 72, file=stream)
    print(
        f"Battleship AI demo | agent={match.agent_label} | enemy={config.enemy} | "
        f"mode={config.mode} | n={config.n} k={config.k} hp={config.ship_hp}",
        file=stream,
    )
    print(
        f"seed={match.seed} game_index={match.game_index} "
        f"reveal_p={config.reveal_p:g} allow_backward={config.allow_backward}",
        file=stream,
    )
    print("=" * 72, file=stream)

    while not match.done:
        outcome = match.step()
        print(format_turn_line(match, outcome), file=stream)
        ship_cells = (
            match.game.render_cells() if show_ship else None
        )
        print(render_board(config.n, match.history, ship_cells), file=stream)
        if show_ship:
            head, tail = match.game.render_cells()
            print(
                f"  ship: head={head} tail={tail} "
                f"heading={HEADING_NAMES[match.game.heading]}",
                file=stream,
            )
        if outcome.sunk:
            print("  -> ship sunk!", file=stream)
            break
        if match.done:
            print("  -> turn limit reached.", file=stream)

    print("-" * 72, file=stream)
    print(match.result_summary(), file=stream)
    print(
        f"Turns: {match.turns} | Shells: {match.shells} | "
        f"total decision time: {sum(match.decision_times) * 1000.0:.2f} ms",
        file=stream,
    )
    if match.agent is not None and match.agent.uses_belief:
        entropies = match.entropy_history
        if entropies:
            print(
                f"Belief entropy: first={entropies[0]:.2f} bits, "
                f"last={entropies[-1]:.2f} bits",
                file=stream,
            )
    print("=" * 72, file=stream)
    return match


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m battleship.play",
        description="Play one console game of Battleship against an evading ship.",
    )
    parser.add_argument("--agent", choices=AGENTS, default="HMM", help="agent to use (default HMM)")
    parser.add_argument(
        "--assumed-enemy",
        choices=ENEMIES,
        default=None,
        help="movement model assumed by the HMM agent (default: real enemy)",
    )
    parser.add_argument(
        "--agent-method",
        default="",
        help="algorithm variant: SEARCH (bfs/dfs/ucs/astar) or GAME (minimax/expectiminimax/alphabeta)",
    )
    parser.add_argument("--enemy", choices=ENEMIES, default="E1", help="real enemy model (default E1)")
    parser.add_argument("--mode", choices=("A", "B"), default="A", help="observation mode (default A)")
    parser.add_argument("--seed", type=int, default=3, help="random seed (default 3)")
    parser.add_argument("--n", type=int, default=10, help="board side length (default 10)")
    parser.add_argument("--k", type=int, default=3, help="shells per salvo (default 3)")
    parser.add_argument("--ship-hp", type=int, default=3, help="ship hit points (default 3)")
    parser.add_argument("--max-turns", type=int, default=60, help="turn limit (default 60)")
    parser.add_argument(
        "--reveal-p",
        type=parse_probability,
        default=DEFAULT_REVEAL_P,
        help="reveal probability, decimal or fraction (default 1/30)",
    )
    parser.add_argument("--radar-p", type=float, default=0.7, help="Mode-B radar accuracy (default 0.7)")
    parser.add_argument(
        "--allow-backward",
        action="store_true",
        help="enable the backward ship action (default off)",
    )
    parser.add_argument(
        "--show-ship",
        action="store_true",
        help="show the hidden ship's current cells and heading after each turn",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        config = Config(
            n=args.n,
            k=args.k,
            ship_hp=args.ship_hp,
            max_turns=args.max_turns,
            mode=args.mode,
            reveal_p=args.reveal_p,
            radar_p=args.radar_p,
            allow_backward=args.allow_backward,
            agent=args.agent,
            enemy=args.enemy,
            assumed_enemy=args.assumed_enemy,
            agent_method=args.agent_method,
            seed=args.seed,
        )
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    run_console(config, show_ship=args.show_ship)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
