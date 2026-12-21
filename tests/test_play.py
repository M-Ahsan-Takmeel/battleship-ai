"""Tests for the console demo (headless, no Tk required)."""

from __future__ import annotations

import io
import os
import subprocess
import sys

from battleship.config import Config
from battleship.play import (
    format_turn_line,
    main,
    render_board,
    run_console,
)
from battleship.game import Observation


def test_render_board_unshot_miss_hit_and_ship() -> None:
    board = render_board(3, [])
    assert "0  1  2" in board
    assert board.count(".") == 9

    class FakeOutcome:
        salvo = (0, 4)
        hits = (True, False)

    text = render_board(3, [FakeOutcome()])  # type: ignore[list-item]
    assert "X" in text and "o" in text
    # Ship overlay marks head H and tail T unless covered by a hit.
    with_ship = render_board(3, [FakeOutcome()], ship_cells=(0, 1))  # type: ignore[list-item]
    lines = with_ship.splitlines()
    # Row 0 has hit at cell 0 -> stays X; cell 1 (tail) -> T; cell 2 unshot.
    assert lines[1].split()[1:] == ["X", "T", "."]
    # Head on a hit cell stays X, tail on a miss cell becomes T? cell 4 was a
    # miss; a ship cell overrides a plain miss marker with T.
    with_ship2 = render_board(3, [FakeOutcome()], ship_cells=(4, 5))  # type: ignore[list-item]
    assert with_ship2.splitlines()[2].split()[1:] == [".", "H", "T"]


def test_run_console_prints_boards_summary_and_respects_show_ship() -> None:
    cfg = Config(
        n=6, k=2, ship_hp=2, max_turns=12, agent="HMM", enemy="E1", mode="A", seed=3
    )
    buffer = io.StringIO()
    match = run_console(cfg, show_ship=False, out=buffer)
    text = buffer.getvalue()
    assert "Battleship AI demo" in text
    assert "Turn  1" in text
    assert ("WIN:" in text) or ("LOSS:" in text)
    assert "Turns:" in text and "Shells:" in text
    assert "ship:" not in text  # hidden unless --show-ship
    assert match.game.done
    # Belief entropy summary is printed for HMM.
    assert "Belief entropy:" in text

    buffer2 = io.StringIO()
    run_console(cfg, show_ship=True, out=buffer2)
    text2 = buffer2.getvalue()
    assert "ship: head=" in text2 and "heading=" in text2
    assert " H " in text2 or " T " in text2 or "H" in text2


def test_format_turn_line_marks_hits_reveal_and_radar() -> None:
    cfg = Config(n=5, k=2, ship_hp=3, max_turns=5, agent="HMM", enemy="E0", mode="B", seed=1)
    from battleship.match import Match

    match = Match(cfg)
    outcome = match.step()
    line = format_turn_line(match, outcome)
    assert "Turn  1" in line
    assert "salvo=[" in line
    assert "HP=" in line
    # Mode B produces a radar report on non-final moved turns.
    if not outcome.sunk:
        assert "radar=" in line
    # Synthetic outcome with reveal and action.
    fake = type(outcome)(
        turn=2,
        salvo=(0, 1),
        hits=(True, False),
        damage=1,
        hp_after=1,
        sunk=False,
        reveal=5,
        state_before=5,
        moved=True,
        action=1,
        state_after=5,
        radar=7,
    )
    line2 = format_turn_line(match, fake)
    assert "REVEAL(pre-move" in line2
    assert "radar=7" in line2
    assert "enemy=left" in line2


def test_console_main_runs_with_default_cli() -> None:
    # Small board keeps the test quick; still exercises argparse -> Config -> play.
    rc = main(
        [
            "--agent",
            "HMM",
            "--enemy",
            "E1",
            "--mode",
            "A",
            "--seed",
            "3",
            "--n",
            "6",
            "--k",
            "2",
            "--max-turns",
            "12",
        ]
    )
    assert rc == 0


def test_console_module_subprocess() -> None:
    env = dict(os.environ)
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "battleship.play",
            "--agent",
            "HMM",
            "--enemy",
            "E1",
            "--mode",
            "A",
            "--seed",
            "3",
            "--n",
            "6",
            "--k",
            "2",
            "--max-turns",
            "10",
            "--show-ship",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Battleship AI demo" in proc.stdout
    assert "ship: head=" in proc.stdout
    assert ("WIN:" in proc.stdout) or ("LOSS:" in proc.stdout)


def test_console_rejects_invalid_probability() -> None:
    import pytest

    with pytest.raises(SystemExit) as info:
        main(["--reveal-p", "2"])
    assert info.value.code == 2
