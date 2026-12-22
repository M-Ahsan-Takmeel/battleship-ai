"""Tests for GUI helpers and (when a display exists) an app smoke test."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from battleship import gui
from battleship.config import Config


# ---------------------------------------------------------------------------
# Pure helpers (always run, no display needed)
# ---------------------------------------------------------------------------
def test_ship_motion_eases_and_takes_short_turn_across_north() -> None:
    west = gui.ship_pose(4 * 23 + 3, 10)
    north = gui.ship_pose(4 * 3, 10)
    assert west == (3.5, 2.5, 270)
    assert gui.interpolate_ship(west, north, 0) == west
    assert gui.interpolate_ship(west, north, 0.5) == (3.5, 1.5, 315)
    assert gui.interpolate_ship(north, west, 0.5) == (3.5, 1.5, 315)
    assert gui.interpolate_ship(west, north, 1) == north
    assert gui.interpolate_ship(west, north, 0.25)[1] > 2.0
    assert gui.interpolate_ship(west, north, 0.75)[1] < 1.0


def test_blend_hex_boundaries_and_midpoint() -> None:
    assert gui.blend_hex("#000000", "#ffffff", 0.0) == "#000000"
    assert gui.blend_hex("#000000", "#ffffff", 1.0) == "#ffffff"
    assert gui.blend_hex("#000000", "#ffffff", 0.5) == "#808080"
    # Clamping outside [0, 1].
    assert gui.blend_hex("#ff0000", "#00ff00", -1.0) == "#ff0000"
    assert gui.blend_hex("#ff0000", "#00ff00", 5.0) == "#00ff00"


def test_salvo_cell_color_fades_with_age_and_distinguishes_hit_miss() -> None:
    latest_hit = gui.salvo_cell_color(True, 0)
    older_hit = gui.salvo_cell_color(True, 3)
    oldest_hit = gui.salvo_cell_color(True, 50)
    latest_miss = gui.salvo_cell_color(False, 0)
    older_miss = gui.salvo_cell_color(False, 2)
    assert latest_hit.upper() == gui.HIT_COLOR.upper()
    assert latest_miss.upper() == gui.MISS_COLOR.upper()
    assert older_hit != latest_hit
    assert oldest_hit != older_hit
    assert older_miss != latest_miss
    # Fades are capped, so very old shots remain visible.
    assert gui.salvo_cell_color(True, 500) == gui.salvo_cell_color(True, 100)
    assert latest_hit != latest_miss


def test_heat_color_scaling() -> None:
    low = gui.heat_color(0.0, 1.0)
    high = gui.heat_color(1.0, 1.0)
    mid = gui.heat_color(0.5, 1.0)
    assert low.upper() == gui.HEAT_LOW_COLOR.upper()
    assert high.upper() == gui.HEAT_HIGH_COLOR.upper()
    assert low != mid != high
    # p > vmax is clamped.
    assert gui.heat_color(2.0, 1.0) == high
    # Zero vmax must not divide by zero.
    assert gui.heat_color(0.0, 0.0) == gui.UNKNOWN_CELL


def test_cell_at_canvas_geometry_roundtrip() -> None:
    n, size, margin = 10, gui.BOARD_SIZE, int(gui.BOARD_MARGIN)
    left, cell = gui.board_grid_geometry(n, size, margin)
    assert left == pytest.approx(margin)
    for row, col in [(0, 0), (3, 7), (9, 9)]:
        x = left + (col + 0.5) * cell
        y = left + (row + 0.5) * cell
        assert gui.cell_at_canvas(x, y, n, size, margin) == row * n + col
    # Outside the grid (label margin, beyond right edge).
    assert gui.cell_at_canvas(1.0, 1.0, n, size, margin) is None
    assert gui.cell_at_canvas(size - 1, size - 1, n, size, margin) is None


def test_format_decision_time() -> None:
    assert gui.format_decision_time(0.0) == "0.00 ms"
    assert gui.format_decision_time(0.012345) == "12.35 ms"


def test_gui_imports_headless_without_tkinter(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reloading the module with tkinter import blocked must not raise.
    import builtins
    import importlib

    real_import = builtins.__import__

    def blocked(name: str, *args: object, **kwargs: object) -> object:
        if name == "tkinter" or name.startswith("tkinter."):
            raise ImportError("simulated missing tkinter")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", blocked)
    try:
        module = importlib.reload(gui)
        assert module.TK_AVAILABLE is False
        assert "simulated" in str(module.TK_IMPORT_ERROR)
        assert module.main([]) == 0
        with pytest.raises(RuntimeError):
            module.BattleshipApp()
    finally:
        monkeypatch.undo()
        importlib.reload(gui)


def test_gui_module_starts_without_display_without_crashing() -> None:
    env = dict(os.environ)
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    proc = subprocess.run(
        [sys.executable, "-m", "battleship.gui"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "No display available" in proc.stderr or "Tkinter is not available" in proc.stderr
    assert "Traceback" not in proc.stderr


# ---------------------------------------------------------------------------
# Live app smoke test (skipped automatically when no display can be opened)
# ---------------------------------------------------------------------------
def _make_app(initial: Config):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except Exception as exc:  # pragma: no cover - headless environment
        pytest.skip(f"no display available for Tk: {exc}")
    root.withdraw()
    app = gui.BattleshipApp(root, initial_config=initial)
    return root, app


def test_ship_frames_move_only_overlay_and_cancel_on_changes(monkeypatch) -> None:
    root, app = _make_app(Config(n=16, agent="HMM", enemy="E2", seed=12334))
    try:
        app.show_ship_var.set(True)
        app._draw_board()
        canvas = app.board_canvas
        start = canvas.coords("ship")
        # Drive the animation clock explicitly, without sleeping in the test.
        frames = {}

        def schedule(delay, callback):
            frames["pending"] = callback
            return "pending"

        monkeypatch.setattr(root, "after", schedule)
        monkeypatch.setattr(root, "after_cancel", frames.pop)
        now = 0.0
        monkeypatch.setattr(gui, "time", SimpleNamespace(perf_counter=lambda: now))
        app._step_once()
        assert canvas.coords("ship") == start
        items = canvas.find_all()
        now = 0.18
        frames.pop("pending")()
        middle = canvas.coords("ship")
        assert middle != start
        now = 0.37
        frames.pop("pending")()
        end = canvas.coords("ship")
        assert end != middle and end != start
        assert canvas.find_all() == items
        assert not frames
        app._draw_board()
        assert canvas.coords("ship") == end

        app._step_once()
        app._undo_last()
        assert not frames and canvas.coords("ship") == end
        app._step_once()
        app._reset_game()
        assert not frames and canvas.coords("ship") == start
        app._step_once()
        app.show_ship_var.set(False)
        app._draw_board()
        assert not frames and not canvas.find_withtag("ship")
    finally:
        app._on_close()


def test_shot_history_toggle_preserves_turns() -> None:
    root, app = _make_app(Config(n=10, agent="SEARCH", seed=12334))
    try:
        app._step_once()
        app._step_once()
        canvas = app.board_canvas
        latest = len(canvas.find_all())
        assert not app.show_history_var.get()
        app.show_history_var.set(True)
        app._draw_board()
        assert len(canvas.find_all()) == latest + app.match.config.k
        app.show_history_var.set(False)
        app._draw_board()
        assert len(canvas.find_all()) == latest
        assert len(app.match.history) == 2
    finally:
        app._on_close()


def test_gui_app_agent_step_play_pause_and_heatmap_toggle() -> None:
    cfg = Config(
        n=6, k=2, ship_hp=2, max_turns=12, agent="HMM", enemy="E2", mode="A", seed=3
    )
    root, app = _make_app(cfg)
    try:
        root.update()
        assert app.match is not None
        assert app.match.agent_label == "HMM"
        assert "0 / 12" in app.turn_var.get()
        assert "bits" in app.entropy_var.get()

        # Step one turn: status, board, heatmap and entropy chart all update.
        app._step_once()
        root.update()
        assert app.match.turns == 1
        assert app.match.config.k == 2
        assert len(app.match.history) == 1
        assert app.turn_var.get().startswith("1 /")
        assert len(app.board_canvas.find_all()) > 50
        assert len(app.heat_canvas.find_all()) > 10
        # Belief heatmap toggle hides the coloured cells and shows a message.
        app.show_belief_var.set(False)
        app._draw_heatmap()
        root.update()
        assert "hidden" in app.heat_info_var.get()
        app.show_belief_var.set(True)
        app._draw_heatmap()
        root.update()
        assert "max p=" in app.heat_info_var.get()

        # Reveal ship overlay adds items to the board canvas.
        before = len(app.board_canvas.find_all())
        app.show_ship_var.set(True)
        app._draw_board()
        root.update()
        assert len(app.board_canvas.find_all()) > before

        # Play/Pause is non-blocking (after scheduled, no blocking loop).
        app.play_btn.invoke()
        root.update()
        assert app.playing is True
        assert app.play_btn.cget("text") == "Pause"
        app.play_btn.invoke()
        root.update()
        assert app.playing is False
        assert app.play_btn.cget("text") == "Play"

        # Reset restores a fresh game with the same agent and seed.
        app._reset_game()
        root.update()
        assert app.match.turns == 0
        assert app.match.human is False
        assert app.match.config == cfg
    finally:
        app._on_close()


def test_gui_app_human_mode_click_and_fire() -> None:
    cfg = Config(
        n=5, k=2, ship_hp=3, max_turns=8, agent="HMM", enemy="E0", mode="A", seed=1
    )
    root, app = _make_app(cfg)
    try:
        app.agent_var.set("Human")
        app._on_agent_change()
        app._new_game()
        root.update()
        assert app.human is True
        assert app.match.human is True
        assert str(app.fire_btn.cget("state")) == "disabled"
        assert str(app.play_btn.cget("state")) == "disabled"
        assert str(app.step_btn.cget("state")) == "disabled"
        assert "click 2 cells" in app.info_var.get()

        margin = app._board_margin
        cell = app._board_cell

        class Event:
            pass

        # Select cell 0 then cell 1.
        for c in (0, 1):
            event = Event()
            event.x = margin + (c % 5 + 0.5) * cell
            event.y = margin + (c // 5 + 0.5) * cell
            app._on_board_click(event)
        root.update()
        assert app.selected_cells == [0, 1]
        assert str(app.fire_btn.cget("state")) == "normal"

        # Clicking a third cell keeps the first two (warning shown).
        event = Event()
        event.x = margin + 2.5 * cell
        event.y = margin + 0.5 * cell
        app._on_board_click(event)
        assert app.selected_cells == [0, 1]
        assert "Already selected" in app.info_var.get()

        # Clicking a selected cell deselects it and disables Fire again.
        event = Event()
        event.x = margin + 0.5 * cell
        event.y = margin + 0.5 * cell
        app._on_board_click(event)
        assert app.selected_cells == [1]
        assert str(app.fire_btn.cget("state")) == "disabled"

        # Reselect cell 0 and fire.
        event.x = margin + 0.5 * cell
        event.y = margin + 0.5 * cell
        app._on_board_click(event)
        app._fire_selected()
        root.update()
        assert app.match.turns == 1
        assert app.match.history[-1].salvo == (0, 1)
        assert app.selected_cells == []
        assert "n/a (human)" in app.entropy_var.get()
    finally:
        app._on_close()


def test_gui_app_invalid_settings_do_not_crash() -> None:
    cfg = Config(n=6, k=2, ship_hp=2, max_turns=10, agent="HMM", enemy="E2", seed=1)
    root, app = _make_app(cfg)
    try:
        app.reveal_var.set("not-a-number")
        old_match = app.match
        app._new_game()
        root.update()
        assert app.match is old_match  # game kept, error reported in info line
        assert "Invalid settings" in app.info_var.get()

        app.reveal_var.set("0.5")
        app.k_var.set("999")  # > n*n
        app._new_game()
        assert app.match is old_match
        assert "Invalid settings" in app.info_var.get()

        app.k_var.set("2")
        app.reveal_var.set("1/30")
        app.assumed_var.set("E0")
        app._new_game()
        root.update()
        assert app.match.config.assumed_enemy == "E0"
        assert app.match.agent_label == "HMM@E0"
        # Assumed-model widget is enabled only for HMM; the method widget is
        # enabled only for agents with selectable algorithms.
        app.agent_var.set("QL")
        app._on_agent_change()
        assert str(app.assumed_combo.cget("state")) == "disabled"
        assert str(app.method_combo.cget("state")) == "disabled"
        app.agent_var.set("HMM")
        app._on_agent_change()
        assert str(app.assumed_combo.cget("state")) == "readonly"
        assert str(app.method_combo.cget("state")) == "disabled"
        app.agent_var.set("SEARCH")
        app._on_agent_change()
        assert str(app.method_combo.cget("state")) == "readonly"
        assert app.method_var.get() == "astar"
        app.agent_var.set("GAME")
        app._on_agent_change()
        assert app.method_var.get() == "alphabeta"
    finally:
        app._on_close()


def test_gui_app_undo_restores_previous_turn_and_clears_on_new_game() -> None:
    cfg = Config(
        n=6, k=2, ship_hp=2, max_turns=12, agent="HMM", enemy="E2", mode="A", seed=3
    )
    root, app = _make_app(cfg)
    try:
        root.update()
        assert str(app.undo_btn.cget("state")) == "disabled"

        app._step_once()
        root.update()
        assert app.match.turns == 1
        shells_after_one = app.match.shells
        hp_after_one = app.match.game.hp
        assert str(app.undo_btn.cget("state")) == "normal"

        app._step_once()
        root.update()
        assert app.match.turns == 2
        app._undo_last()
        root.update()
        assert app.match.turns == 1
        assert app.match.shells == shells_after_one
        assert app.match.game.hp == hp_after_one
        assert app.turn_var.get().startswith("1 /")
        assert "Undid last turn" in app.info_var.get()

        app._undo_last()
        root.update()
        assert app.match.turns == 0
        assert str(app.undo_btn.cget("state")) == "disabled"
        app._undo_last()
        assert "Nothing to undo" in app.info_var.get()

        app._step_once()
        root.update()
        app._new_game()
        root.update()
        assert app.match.turns == 0
        assert str(app.undo_btn.cget("state")) == "disabled"
    finally:
        app._on_close()


def test_gui_app_mode_a_only_and_reveal_probability_editable() -> None:
    cfg = Config(
        n=6, k=2, ship_hp=2, max_turns=10, agent="HMM", enemy="E2", mode="B", seed=1
    )
    root, app = _make_app(cfg)
    try:
        root.update()
        # Even a Mode-B config is normalised to Mode A in the dashboard.
        assert app.mode_var.get() == "A"
        assert app.match.config.mode == "A"
        assert "Mode A only" in app.mode_fixed_label.cget("text")

        # Reveal probability is editable and used by the next New game.
        app.reveal_var.set("0.25")
        app._new_game()
        root.update()
        assert app.match.config.mode == "A"
        assert app.match.config.reveal_p == pytest.approx(0.25)

        # Invalid probability is rejected without replacing the current game.
        old_match = app.match
        app.reveal_var.set("2")
        app._new_game()
        assert app.match is old_match
        assert "Invalid settings" in app.info_var.get()
    finally:
        app._on_close()


def test_gui_agents_view_is_distinct_from_settings_and_has_mode_help() -> None:
    cfg = Config(n=6, k=2, ship_hp=2, max_turns=10, agent="HMM", enemy="E2", seed=1)
    root, app = _make_app(cfg)
    try:
        root.update()
        app._on_nav("agents")
        root.update()
        assert app.title_var.get() == "Agents"
        assert app._current_view == "agents"
        assert app._drawer_open is False
        assert app.agents_view.winfo_manager() == "grid"

        app._select_agent_from_card("CSP")
        root.update()
        assert app.agent_var.get() == "CSP"
        assert "Constraint satisfaction" in app.drawer_agent_help_var.get()
        assert "CSP selected" in app.agents_note_var.get()
        assert "Reveal probability" in gui.MODE_A_DETAIL
        assert not hasattr(gui, "MODE_B_DETAIL")

        app._on_nav("settings")
        root.update()
        assert app._drawer_open is True
        assert app.title_var.get() == "Settings"
        app._close_drawer()
        root.update()
        assert app._drawer_open is False
        assert app.title_var.get() == "Agents"
        assert app._active_nav == "agents"
        assert app._current_view == "agents"
    finally:
        app._on_close()
