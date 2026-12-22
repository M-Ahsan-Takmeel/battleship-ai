"""Tkinter GUI for the Battleship AI project.

Run with ``python -m battleship.gui``.  The GUI only *presents* the game: all
rules live in :mod:`battleship.game`, all agents in :mod:`battleship.agents`
and the coordinator is :class:`battleship.match.Match`.  The module imports
cleanly without a display; :func:`main` then prints a friendly message and
returns 0 instead of raising ``TclError``.

Features
--------
* Bright high-contrast command-centre dashboard: deep-navy icon sidebar,
  top bar with search, live status pill and New game, four KPI cards with live
  sparklines, a Live engagement card with a large board, mission panel and a
  compact "What is this agent doing?" explainer, a Belief heatmap with symbol
  legend and entropy area chart, Agent-performance bars loaded from
  ``results/exp1_main.csv``, a Salvo-outcomes donut and a Recent-turns log.
* Board canvas: current shots (red hit cells, grey miss dots, older salvos
  optionally faded into view), reveal highlights, human selection outlines and an optional
  hidden-ship overlay drawn from the supplied ship photo, rotated to its
  heading and spanning the two ship cells (grid fallback if Pillow/image
  loading is unavailable).
* Belief heatmap: per-cell marginal probability for belief agents, with a
  show toggle, max-marginal read-out and a light-sky-to-deep-blue ramp.
* Mode A only: hit/miss feedback on every salvo plus the rare pre-move
  reveal; its probability is editable in the Settings drawer.
* Agents page: selectable roster of the nine syllabus agents (SEARCH, GAME,
  LP, BAYES, HMM, QL, CSP, LOGIC, GA) plus Human, each with week/topic badges
  and short descriptions, and a Mode A / reveal-probability explainer.
* Mission-control drawer (Settings): agent, agent method, assumed model,
  enemy, board, reveal probability, speed, reveal and backward toggles,
  selected agent help, and Reset / Undo / Step / Play / Fire controls.
* Undo: restores the state before the last turn (and pending human salvo), or
  Ctrl+Z; cleared by New game/Reset.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from .config import (
    AGENT_FILES,
    AGENT_METHODS,
    AGENT_NAMES,
    AGENT_TOPICS,
    AGENT_WEEKS,
    AGENTS,
    DEFAULT_METHODS,
    DEFAULT_REVEAL_P,
    ENEMIES,
    Config,
    parse_probability,
)
from .game import TurnOutcome
from .match import Match

try:  # tkinter is part of the standard library but needs a Tk build.
    import tkinter as tk
    from tkinter import ttk

    TK_AVAILABLE = True
    TK_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - depends on the Python build
    tk = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]
    TK_AVAILABLE = False
    TK_IMPORT_ERROR = exc


# ---------------------------------------------------------------------------
# Colours, fonts and pure drawing helpers (unit-tested without a display)
# ---------------------------------------------------------------------------
# Dashboard design tokens (bright, high-contrast "command centre" theme for
# projectors: deep-navy sidebar + soft off-white canvas + white cards + dark
# ink + accessible saturated accents).
APP_BG = "#eaf0f7"
SHELL_BG = "#eaf0f7"
SIDEBAR_BG = "#0f2744"  # deep navy
CARD_BG = "#ffffff"
CARD_BG_ALT = "#f8fafc"
CARD_HEAD_BG = "#f8fafc"
INPUT_BG = "#ffffff"
CARD_BORDER = "#cbd5e1"
BORDER_SOFT = "#dbe4ee"
TEXT_COLOR = "#0f172a"
TEXT_SOFT = "#1e293b"
MUTED_COLOR = "#475569"
MUTED_DARK = "#334155"
ICON_MUTED = "#cbd5e1"
ACCENT_COLOR = "#047857"  # strong emerald accent
ACCENT_SOFT = "#d1fae5"
ACCENT_INK = "#ffffff"
BLUE_COLOR = "#1d4ed8"
BLUE_SOFT = "#dbeafe"
ORANGE_COLOR = "#c2410c"
ORANGE_SOFT = "#ffedd5"
RED_COLOR = "#b91c1c"
PURPLE_COLOR = "#6d28d9"
YELLOW_COLOR = "#a16207"

HEAT_LOW_COLOR = "#e0f2fe"
HEAT_HIGH_COLOR = "#1e3a8a"

BOARD_BG = "#f8fafc"
GRID_COLOR = "#94a3b8"
HIT_COLOR = "#dc2626"  # red
MISS_COLOR = "#475569"  # dark slate
REVEAL_COLOR = "#b45309"  # amber outline for a reveal
SHIP_COLOR = "#047857"  # green overlay / heading arrow when "Reveal ship"
SELECT_COLOR = "#ea580c"  # orange outline for human-selected cells
UNKNOWN_CELL = "#ffffff"

FONT_FAMILY = "Liberation Sans"
MONO_FAMILY = "DejaVu Sans Mono"

BOARD_SIZE = 380
BOARD_MARGIN = 10
HEAT_SIZE = 210
HEAT_MARGIN = 8

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

ACTION_NAMES = ("forward", "left", "right", "backward")
# Tk on Windows can round a 16 ms wait up to two system timer ticks.
SHIP_FRAME_MS = 10 if sys.platform == "win32" else 16
ShipPose = tuple[float, float, float]  # bow cell centre (x, y), clockwise degrees


def ship_pose(state: int, n: int) -> ShipPose:
    head, heading = divmod(int(state), 4)
    row, col = divmod(head, n)
    return col + 0.5, row + 0.5, heading * 90.0


def interpolate_ship(start: ShipPose, end: ShipPose, progress: float) -> ShipPose:
    """Ease the bow along its path while the stern swings through the shorter arc."""
    if progress <= 0:
        return start
    if progress >= 1:
        return end
    t = progress * progress * (3 - 2 * progress)
    x, y, angle = start
    dx, dy = end[0] - x, end[1] - y
    turn = (end[2] - angle + 180) % 360 - 180
    return x + dx * t, y + dy * t, (angle + turn * t) % 360


AGENT_DESCRIPTIONS: dict[str, str] = {
    "SEARCH": "BFS / DFS / UCS / A*",
    "GAME": "Minimax / expectiminimax / alpha-beta",
    "LP": "Mixed strategy via simplex",
    "BAYES": "Bayesian network filter",
    "HMM": "HMM forward / matched model",
    "QL": "Q-learning over MDP tactics",
    "CSP": "AC-3 / MRV / LCV backtracking",
    "LOGIC": "Propositional KB + DPLL SAT",
    "GA": "Evolved scoring heuristic",
}
AGENT_HELP: dict[str, str] = {
    "SEARCH": "Search (Weeks 2–3) — treats the board as a graph and fires in "
    "BFS, DFS, UCS or A* order; contact cells become the A* goal.",
    "GAME": "Game theory (Weeks 4–5) — builds a depth-2 MAX-shot / MIN-enemy "
    "tree, or expectiminimax with chance nodes, or alpha-beta pruning.",
    "LP": "Linear programming (Weeks 5 & 11) — solves a small zero-sum "
    "matrix game with the simplex method and samples a mixed strategy.",
    "BAYES": "Bayesian networks (Week 6) — keeps a probability for every "
    "hidden ship state and updates it with Bayes' rule on hits, misses and "
    "reveals, without a motion prediction step.",
    "HMM": "HMM forward algorithm (Week 7) — Bayesian measurement update plus "
    "a forward prediction step through the enemy motion model; Assumed model "
    "lets you test a wrong model.",
    "QL": "MDP / reinforcement learning (Week 8) — tabular Q-learning chooses "
    "between tactics (hunt, track, sweep, etc.) and updates values online.",
    "CSP": "Constraint satisfaction (Week 10) — encodes legal ship "
    "placements as constraints, enforces AC-3 arc consistency, then orders "
    "shots with MRV and LCV.",
    "LOGIC": "Logic (Week 12) — builds a propositional knowledge base of "
    "possible ship placements and uses DPLL unit propagation to find cells "
    "that are entailed or possible.",
    "GA": "Genetic algorithms (Week 14) — evolves weights for a cell-scoring "
    "heuristic; the trained genome is loaded from results/ga_genome.json.",
    "Human": "Manual control — pick k cells on the board and press Fire; "
    "the belief heatmap and entropy are shown as n/a.",
}
MODE_A_DETAIL = (
    "Hit/miss feedback on every salvo, plus a rare pre-move reveal. "
    "Reveal probability controls how often a salvo reveals the hidden "
    "ship (default 1/30; edit it in Settings)."
)
ENEMY_SHORT: dict[str, str] = {
    "E0": "Drifter",
    "E1": "Dodger",
    "E2": "Cautious",
}

_PERF_CACHE: dict[tuple[str, str], list[dict[str, float]]] | None = None


def blend_hex(color_a: str, color_b: str, t: float) -> str:
    """Linearly blend two ``#rrggbb`` colours; ``t=0`` gives ``color_a``."""
    t = max(0.0, min(1.0, float(t)))

    def parts(color: str) -> tuple[int, int, int]:
        text = color.lstrip("#")
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)

    ar, ag, ab = parts(color_a)
    br, bg, bb = parts(color_b)
    return "#{:02x}{:02x}{:02x}".format(
        round(ar + (br - ar) * t),
        round(ag + (bg - ag) * t),
        round(ab + (bb - ab) * t),
    )


def salvo_cell_color(hit: bool, age: int) -> str:
    """Fill colour of a shot cell; ``age = 0`` is the most recent salvo.

    Older salvos fade towards the board background so the latest salvo stands
    out while the whole shot history remains visible.
    """
    age = max(0, int(age))
    base = HIT_COLOR if hit else MISS_COLOR
    max_fade = 0.78 if hit else 0.82
    fade = min(max_fade, 0.13 * age)
    return blend_hex(base, BOARD_BG, fade)


def heat_color(probability: float, vmax: float) -> str:
    """Light-sky-to-deep-blue colour for a belief marginal probability.

    Low-probability cells stay pale so they recede, while high-probability
    cells become a strong navy that is easy to read on a projector.
    """
    if vmax <= 0.0:
        return UNKNOWN_CELL
    ratio = max(0.0, min(1.0, float(probability) / float(vmax)))
    # Slight gamma makes small marginals distinguishable.
    return blend_hex(HEAT_LOW_COLOR, HEAT_HIGH_COLOR, ratio**0.65)


def format_decision_time(seconds: float) -> str:
    """Format a decision time (seconds) as milliseconds with 2 decimals."""
    return f"{float(seconds) * 1000.0:.2f} ms"


def format_probability_short(probability: float) -> str:
    """Compact display for a probability: ``1 / 30`` for the default."""
    p = float(probability)
    if math.isclose(p, DEFAULT_REVEAL_P, rel_tol=1e-9):
        return "1 / 30"
    if math.isclose(p, 0.0, abs_tol=1e-12):
        return "0"
    return f"{p:g}"


def load_ship_photo(master: Any, height: int = 64, variant: str = "light") -> Any | None:
    """Load the ship PNG asset as a Tk image, resized to ``height`` pixels.

    Returns ``None`` when the asset or Pillow/Tk image support is unavailable;
    the GUI then simply omits the logo without failing.  The caller must keep
    a reference to the returned image so Tk does not garbage-collect it.
    """
    filename = "ship_light.png" if variant == "light" else "ship_transparent.png"
    path = ASSETS_DIR / filename
    if not path.exists() or not TK_AVAILABLE:
        return None
    try:
        from PIL import Image, ImageTk

        image = Image.open(path).convert("RGBA")
        ratio = float(height) / max(image.height, 1)
        width = max(1, int(round(image.width * ratio)))
        resized = image.resize((width, int(height)), Image.LANCZOS)
        return ImageTk.PhotoImage(resized, master=master)
    except Exception:
        try:
            photo = tk.PhotoImage(file=str(path), master=master)
            factor = max(1, int(photo.height()) // max(int(height), 1))
            return photo.subsample(factor, factor)
        except Exception:
            return None


@lru_cache(maxsize=4)
def _resized_ship(path: Path, length: int) -> Any:
    """Cache the unrotated pixels so animation frames never reload the PNG."""
    from PIL import Image

    with Image.open(path) as source:
        width = max(1, round(source.width * length / source.height))
        return source.convert("RGBA").resize((width, length), Image.LANCZOS)


def load_rotated_ship_photo(
    master: Any,
    length: int,
    angle: float,
    variant: str = "light",
) -> Any | None:
    """Load the ship PNG resized to ``length`` px and rotated ``angle`` degrees.

    Pillow rotates counter-clockwise for positive angles, so callers pass
    clockwise headings as negative angles.  Returns ``None`` when Pillow or
    the asset is unavailable; callers then fall back to a grid marker.
    """
    filename = "ship_light.png" if variant == "light" else "ship_transparent.png"
    path = ASSETS_DIR / filename
    if not TK_AVAILABLE:
        return None
    try:
        from PIL import Image, ImageTk

        resized = _resized_ship(path, max(1, round(length)))
        if abs(float(angle)) > 0.01:
            resized = resized.rotate(
                float(angle), expand=True, resample=Image.BICUBIC
            )
        return ImageTk.PhotoImage(resized, master=master)
    except Exception:
        return None


def load_agent_performance(
    csv_path: Path | None = None,
) -> dict[tuple[str, str], list[dict[str, float]]]:
    """Read exp1 mean-shells/mean-turns rows from ``results/exp1_main.csv``.

    Returns a mapping ``(enemy, mode) -> list of rows`` in :data:`AGENTS`
    order.  Missing or unreadable files give an empty mapping so the GUI keeps
    working without the results directory.
    """
    global _PERF_CACHE
    if csv_path is None and _PERF_CACHE is not None:
        return _PERF_CACHE
    path = csv_path if csv_path is not None else RESULTS_DIR / "exp1_main.csv"
    table: dict[tuple[str, str], list[dict[str, float]]] = {}
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row.get("experiment", "exp1_main") != "exp1_main":
                    continue
                enemy = (row.get("enemy") or "").strip()
                mode = (row.get("mode") or "").strip()
                label = (row.get("agent_label") or row.get("agent") or "").strip()
                if not enemy or not mode or label not in AGENTS:
                    continue
                try:
                    shells = float(row.get("mean_shells", "nan"))
                    turns = float(row.get("mean_turns", "nan"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(shells) and math.isfinite(turns)):
                    continue
                games = 0
                try:
                    games = int(float(row.get("n_games", "0") or 0))
                except (TypeError, ValueError):
                    games = 0
                table.setdefault((enemy, mode), []).append(
                    {
                        "label": label,  # type: ignore[dict-item]
                        "shells": shells,
                        "turns": turns,
                        "games": games,
                    }
                )
    except (OSError, csv.Error, UnicodeError):
        table = {}
    for rows in table.values():
        rows.sort(key=lambda r: AGENTS.index(str(r["label"])))
    if csv_path is None:
        _PERF_CACHE = table
    return table


def rounded_points(
    x1: float, y1: float, x2: float, y2: float, radius: float
) -> list[float]:
    """Polygon points approximating a rounded rectangle for smooth canvases."""
    r = max(0.0, min(float(radius), (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    return [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]


def draw_nav_icon(
    canvas: Any, kind: str, color: str, active: bool, size: int = 44
) -> None:
    """Draw one of the sidebar glyphs on a small canvas."""
    canvas.delete("all")
    bg = SIDEBAR_BG
    if active:
        canvas.create_polygon(
            rounded_points(0, 0, size, size, 13),
            smooth=True,
            splinesteps=16,
            fill=ACCENT_COLOR,
            outline="",
        )
    else:
        canvas.create_polygon(
            rounded_points(0, 0, size, size, 13),
            smooth=True,
            splinesteps=16,
            fill=bg,
            outline="",
        )
    ink = ACCENT_INK if active else color
    cx = size / 2.0
    cy = size / 2.0
    if kind == "overview":
        for dx, dy in ((-7, -7), (1, -7), (-7, 1), (1, 1)):
            canvas.create_rectangle(
                cx + dx, cy + dy, cx + dx + 6, cy + dy + 6,
                outline=ink, width=2,
            )
    elif kind == "battle":
        for index, y in enumerate((cy - 5, cy, cy + 5)):
            canvas.create_line(cx - 8, y, cx + 8, y, fill=ink, width=2)
            dot_x = cx + (-4 if index == 0 else (3 if index == 1 else -1))
            canvas.create_oval(
                dot_x - 2, y - 2, dot_x + 2, y + 2, fill=ink, outline=ink
            )
    elif kind == "agents":
        canvas.create_oval(cx - 4, cy - 8, cx + 4, cy, outline=ink, width=2)
        canvas.create_arc(
            cx - 8, cy + 1, cx + 8, cy + 11,
            start=0, extent=180, style="arc", outline=ink, width=2,
        )
    elif kind == "analytics":
        for index, height in enumerate((8, 14, 6)):
            x = cx - 7 + index * 6
            canvas.create_line(x, cy + 7, x, cy + 7 - height, fill=ink, width=2)
    else:  # settings gear
        canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, outline=ink, width=2)
        for angle in range(0, 360, 45):
            rad = math.radians(angle)
            x1 = cx + math.cos(rad) * 5.5
            y1 = cy + math.sin(rad) * 5.5
            x2 = cx + math.cos(rad) * 8.0
            y2 = cy + math.sin(rad) * 8.0
            canvas.create_line(x1, y1, x2, y2, fill=ink, width=2)


def board_grid_geometry(n: int, size: int, margin: int) -> tuple[float, float]:
    """Return ``(margin_px, cell_px)`` for an ``n x n`` canvas board."""
    cell = (size - 2.0 * margin) / max(int(n), 1)
    return float(margin), float(cell)


def cell_at_canvas(
    x: float, y: float, n: int, size: int, margin: int
) -> int | None:
    """Map canvas coordinates to a cell index, or ``None`` outside the grid."""
    left, cell = board_grid_geometry(n, size, margin)
    if cell <= 0:
        return None
    col = int((x - left) // cell)
    row = int((y - left) // cell)
    if 0 <= row < n and 0 <= col < n:
        return row * n + col
    return None


def grid_label(index: int) -> str:
    """Spreadsheet-style column label: 0 -> ``A``, 25 -> ``Z``, 26 -> ``AA``."""
    if index < 0:
        return ""
    letters = ""
    value = int(index)
    while True:
        letters = chr(ord("A") + value % 26) + letters
        value = value // 26 - 1
        if value < 0:
            break
    return letters


# ---------------------------------------------------------------------------
# GUI application
# ---------------------------------------------------------------------------
class BattleshipApp:
    """Tkinter front end around :class:`battleship.match.Match`."""

    def __init__(
        self,
        root: Any | None = None,
        initial_config: Config | None = None,
        initial_human: bool = False,
    ) -> None:
        if not TK_AVAILABLE:
            raise RuntimeError(
                f"Tkinter is not available: {TK_IMPORT_ERROR}. "
                "Install python3-tk or use python -m battleship.play."
            )
        self.root = root if root is not None else tk.Tk()
        self.root.title("Battleship Command - AI Evading Ship")
        self.root.geometry("1400x880")
        self.root.minsize(1240, 790)
        self.root.configure(bg=APP_BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.ship_photos: list[Any] = []
        self._ship_frame_id: str | None = None
        self._moving_ship: ShipPose | None = None
        self._ship_photo: Any | None = None
        self._ship_photo_key: tuple[int, float] | None = None
        self._perf_canvas: Any | None = None
        self._entropy_canvas: Any | None = None
        self._ship_visual_photo: Any | None = None
        self._ship_visual_height = 0
        self._perf_metric = "shells"
        self._active_nav = "overview"
        self._current_view = "overview"
        self._drawer_open = False
        self._search_placeholder = True
        self._spark_canvases: dict[str, Any] = {}
        self._button_kinds: dict[Any, str] = {}
        self._tag_labels: dict[str, Any] = {}
        self._perf_seg_labels: dict[str, Any] = {}
        self._mode_seg_labels: dict[str, Any] = {}
        self._undo_stack: list[tuple[Match, list[int]]] = []

        cfg = initial_config or Config(agent="HMM", enemy="E1", mode="A", seed=12345)
        # The dashboard exposes Mode A only; keep Config/engine compatibility
        # for experiments but normalise any initial Mode-B request.
        if cfg.mode != "A":
            cfg = cfg.with_(mode="A")
        self.match: Match | None = None
        self.human = False
        self.playing = False
        self._after_id: str | None = None
        self.selected_cells: list[int] = []
        # Board geometry of the last draw, used to map mouse clicks.
        self._board_n = cfg.n
        self._board_size = BOARD_SIZE
        self._board_margin = float(BOARD_MARGIN)
        self._board_cell = 1.0

        self._create_variables(cfg, initial_human)
        self._configure_style()
        self._build_layout()
        self._new_game()

    # -- variables -----------------------------------------------------------
    def _create_variables(self, cfg: Config, initial_human: bool) -> None:
        self.agent_var = tk.StringVar(value="Human" if initial_human else cfg.agent)
        self.assumed_var = tk.StringVar(
            value=cfg.assumed_enemy if cfg.assumed_enemy is not None else "auto"
        )
        self.enemy_var = tk.StringVar(value=cfg.enemy)
        self.mode_var = tk.StringVar(value="A")
        self.k_var = tk.StringVar(value=str(cfg.k))
        self.n_var = tk.StringVar(value=str(cfg.n))
        self.hp_var = tk.StringVar(value=str(cfg.ship_hp))
        self.seed_var = tk.StringVar(value=str(cfg.seed))
        reveal_text = (
            "1/30"
            if math.isclose(cfg.reveal_p, DEFAULT_REVEAL_P, rel_tol=1e-9)
            else f"{cfg.reveal_p:g}"
        )
        self.reveal_var = tk.StringVar(value=reveal_text)
        self.max_turns_var = tk.StringVar(value=str(cfg.max_turns))
        self.method_var = tk.StringVar(
            value=cfg.effective_method if cfg.agent in AGENT_METHODS else ""
        )
        self.backward_var = tk.BooleanVar(value=cfg.allow_backward)
        self.show_ship_var = tk.BooleanVar(value=False)
        self.show_history_var = tk.BooleanVar(value=False)
        self.show_belief_var = tk.BooleanVar(value=True)
        self.speed_var = tk.DoubleVar(value=250.0)
        self.speed_label_var = tk.StringVar(value="250 ms / turn")

        # Status / KPI values (public attributes used by tests).
        self.turn_var = tk.StringVar(value="-")
        self.shells_var = tk.StringVar(value="-")
        self.hp_status_var = tk.StringVar(value="-")
        self.time_var = tk.StringVar(value="-")
        self.entropy_var = tk.StringVar(value="-")
        self.outcome_var = tk.StringVar(value="Press New game to start.")
        self.info_var = tk.StringVar(value="")
        self.heat_info_var = tk.StringVar(value="")
        self.header_status_var = tk.StringVar(value="Ready")

        # Dashboard display values.
        self.title_var = tk.StringVar(value="Overview")
        self.subtitle_var = tk.StringVar(value="Live engagement")
        self.turn_tag_var = tk.StringVar(value="0% elapsed")
        self.turn_sub_var = tk.StringVar(value="awaiting first salvo")
        self.shells_tag_var = tk.StringVar(value="k = 3")
        self.shells_sub_var = tk.StringVar(value="cost so far")
        self.hp_tag_var = tk.StringVar(value="full")
        self.hp_sub_var = tk.StringVar(value="hull intact")
        self.entropy_tag_var = tk.StringVar(value="prior")
        self.entropy_sub_var = tk.StringVar(value="uniform prior")
        self.mission_agent_var = tk.StringVar(value="HMM")
        self.mission_desc_var = tk.StringVar(value="matched model")
        self.mission_agent_help_var = tk.StringVar(
            value=AGENT_HELP["Human" if initial_human else cfg.agent]
        )
        self.drawer_agent_help_var = tk.StringVar(
            value=AGENT_HELP["Human" if initial_human else cfg.agent]
        )
        self.agents_note_var = tk.StringVar(
            value="Select an agent below, then press New game in the top bar to deploy it."
        )
        self.mission_status_var = tk.StringVar(value="Tracking")
        self.enemy_metric_var = tk.StringVar(value=f"{cfg.enemy} · {ENEMY_SHORT.get(cfg.enemy, '')}")
        self.reveal_metric_var = tk.StringVar(value=format_probability_short(cfg.reveal_p))
        self.decision_metric_var = tk.StringVar(value="0.00 ms")
        self.states_metric_var = tk.StringVar(value="- valid")
        self.foot_salvo_var = tk.StringVar(value="—")
        self.foot_hp_var = tk.StringVar(value="-")
        self.foot_turn_var = tk.StringVar(value="0")
        self.heat_max_var = tk.StringVar(value="—")
        self.legend_scale_hi_var = tk.StringVar(value="max")
        self.legend_note_var = tk.StringVar(value="")
        self.entropy_mini_var = tk.StringVar(value="— bits")
        self.perf_sub_var = tk.StringVar(value="Mean shells to sink")
        self.outcomes_sub_var = tk.StringVar(value="Current run · 0 shells")
        self.outcome_miss_var = tk.StringVar(value="0")
        self.outcome_hit_var = tk.StringVar(value="0")
        self.outcome_reveal_var = tk.StringVar(value="0")
        self.donut_center_var = tk.StringVar(value="0")
        self.donut_center_sub_var = tk.StringVar(value="shells")

    # -- ttk styling ---------------------------------------------------------
    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            if "clam" in style.theme_names():
                style.theme_use("clam")
        except Exception:  # pragma: no cover - theme issues are cosmetic
            pass
        style.configure(".", background=APP_BG, foreground=TEXT_COLOR)
        style.configure(
            "Dark.TCombobox",
            fieldbackground=INPUT_BG,
            background=INPUT_BG,
            foreground=TEXT_COLOR,
            arrowcolor=MUTED_COLOR,
            bordercolor=CARD_BORDER,
            lightcolor=CARD_BORDER,
            darkcolor=CARD_BORDER,
            padding=4,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", INPUT_BG), ("disabled", CARD_BG_ALT)],
            foreground=[("readonly", TEXT_COLOR), ("disabled", MUTED_DARK)],
            selectbackground=[("readonly", INPUT_BG)],
            selectforeground=[("readonly", TEXT_COLOR)],
            arrowcolor=[("disabled", "#94a3b8")],
        )
        style.configure(
            "Dark.TSpinbox",
            fieldbackground=INPUT_BG,
            foreground=TEXT_COLOR,
            insertcolor=TEXT_COLOR,
            arrowcolor=MUTED_COLOR,
            bordercolor=CARD_BORDER,
            lightcolor=CARD_BORDER,
            darkcolor=CARD_BORDER,
            padding=4,
        )
        style.configure(
            "Dark.Horizontal.TScale",
            background=CARD_HEAD_BG,
            troughcolor=CARD_BORDER,
            bordercolor=CARD_BORDER,
            lightcolor=ACCENT_COLOR,
            darkcolor=ACCENT_COLOR,
        )
        try:
            self.root.option_add("*TCombobox*Listbox.background", INPUT_BG)
            self.root.option_add("*TCombobox*Listbox.foreground", TEXT_COLOR)
            self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_SOFT)
            self.root.option_add("*TCombobox*Listbox.selectForeground", ACCENT_COLOR)
        except Exception:  # pragma: no cover - optional polish
            pass

    # -- small widget factories ---------------------------------------------
    def _label(
        self,
        parent: Any,
        text: str = "",
        *,
        size: int = 9,
        color: str = TEXT_COLOR,
        bg: str = CARD_BG,
        bold: bool = False,
        textvariable: Any = None,
        **kwargs: Any,
    ) -> Any:
        font = (FONT_FAMILY, size, "bold") if bold else (FONT_FAMILY, size)
        if textvariable is not None:
            return tk.Label(
                parent, textvariable=textvariable, bg=bg, fg=color,
                font=font, **kwargs,
            )
        return tk.Label(parent, text=text, bg=bg, fg=color, font=font, **kwargs)

    def _card(self, parent: Any, **kwargs: Any) -> Any:
        return tk.Frame(
            parent,
            bg=CARD_BG,
            highlightbackground=CARD_BORDER,
            highlightthickness=1,
            **kwargs,
        )

    def _button(
        self,
        parent: Any,
        text: str,
        command: Any,
        kind: str = "dark",
        **kwargs: Any,
    ) -> Any:
        palettes = {
            "dark": ("#e2e8f0", "#cbd5e1", TEXT_COLOR, "#94a3b8", "#f1f5f9"),
            "accent": (ACCENT_COLOR, "#065f46", ACCENT_INK, "#e2e8f0", "#64748b"),
            "fire": (ORANGE_COLOR, "#9a3412", "#ffffff", "#e2e8f0", "#64748b"),
            "soft": (ACCENT_SOFT, "#a7f3d0", ACCENT_COLOR, "#94a3b8", "#f1f5f9"),
        }
        bg, active_bg, fg, disabled_fg, _disabled_bg = palettes.get(
            kind, palettes["dark"]
        )
        padx = kwargs.pop("padx", 10)
        pady = kwargs.pop("pady", 5)
        button = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            activebackground=active_bg,
            fg=fg,
            activeforeground=fg,
            disabledforeground=disabled_fg,
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=(FONT_FAMILY, 8, "bold"),
            padx=padx,
            pady=pady,
            **kwargs,
        )
        self._button_kinds[button] = kind
        return button

    def _set_button_enabled(self, button: Any, enabled: bool) -> None:
        palettes = {
            "dark": ("#e2e8f0", "#cbd5e1", TEXT_COLOR, "#94a3b8", "#f1f5f9"),
            "accent": (ACCENT_COLOR, "#065f46", ACCENT_INK, "#e2e8f0", "#64748b"),
            "fire": (ORANGE_COLOR, "#9a3412", "#ffffff", "#e2e8f0", "#64748b"),
            "soft": (ACCENT_SOFT, "#a7f3d0", ACCENT_COLOR, "#94a3b8", "#f1f5f9"),
        }
        kind = self._button_kinds.get(button, "dark")
        bg, active_bg, fg, disabled_fg, disabled_bg = palettes[kind]
        if enabled:
            button.configure(
                state="normal",
                bg=bg,
                activebackground=active_bg,
                fg=fg,
                activeforeground=fg,
            )
        else:
            button.configure(
                state="disabled",
                bg=disabled_bg,
                activebackground=disabled_bg,
                fg=disabled_fg,
                activeforeground=disabled_fg,
            )

    def _checkbutton(
        self,
        parent: Any,
        text: str,
        variable: Any,
        command: Any = None,
        bg: str = CARD_HEAD_BG,
    ) -> Any:
        return tk.Checkbutton(
            parent,
            text=text,
            variable=variable,
            command=command,
            bg=bg,
            fg=TEXT_SOFT,
            activebackground=bg,
            activeforeground=TEXT_COLOR,
            selectcolor=INPUT_BG,
            highlightthickness=0,
            bd=0,
            font=(FONT_FAMILY, 8),
        )

    def _card_heading(
        self, parent: Any, title: str, subtitle: str = ""
    ) -> tuple[Any, Any]:
        head = tk.Frame(parent, bg=CARD_BG)
        head.pack(fill="x", padx=16, pady=(7, 0))
        left = tk.Frame(head, bg=CARD_BG)
        left.pack(side="left", anchor="n")
        self._label(left, title, size=12, bold=True, bg=CARD_BG).pack(anchor="w")
        sub_label = None
        if subtitle:
            sub_label = self._label(
                left, subtitle, size=8, color=MUTED_COLOR, bg=CARD_BG
            )
            sub_label.pack(anchor="w", pady=(2, 0))
        return head, sub_label

    # -- layout --------------------------------------------------------------
    def _build_layout(self) -> None:
        self.app_shell = tk.Frame(
            self.root,
            bg=SHELL_BG,
            highlightbackground=CARD_BORDER,
            highlightthickness=1,
        )
        self.app_shell.pack(fill="both", expand=True, padx=12, pady=5)

        self._build_sidebar(self.app_shell)

        viewport = tk.Canvas(self.app_shell, bg=SHELL_BG, highlightthickness=0)
        scroll = ttk.Scrollbar(self.app_shell, orient="vertical", command=viewport.yview)
        scroll.pack(side="right", fill="y")
        viewport.configure(yscrollcommand=scroll.set)
        viewport.pack(side="left", fill="both", expand=True, padx=10, pady=4)
        self.main_area = tk.Frame(viewport, bg=SHELL_BG)
        dashboard = viewport.create_window(0, 0, anchor="nw", window=self.main_area)

        def fit_dashboard(_event: Any) -> None:
            width = viewport.winfo_width()
            height = max(viewport.winfo_height(), self.main_area.winfo_reqheight())
            viewport.itemconfigure(dashboard, width=width, height=height)
            viewport.configure(scrollregion=(0, 0, width, height))

        viewport.bind("<Configure>", fit_dashboard)
        self.main_area.bind("<Configure>", fit_dashboard)
        self.root.bind("<MouseWheel>", lambda e: viewport.yview_scroll(-int(e.delta / 120), "units"))
        self.main_area.grid_columnconfigure(0, weight=1)
        self.main_area.grid_rowconfigure(2, minsize=410)
        self.main_area.grid_rowconfigure(3, weight=1, minsize=180)

        self._build_topbar()
        self._build_kpis()
        self._build_main_row()
        self._main_row.bind("<Configure>", fit_dashboard)
        self._build_bottom_row()
        self._build_agents_view()

        footer = tk.Frame(self.main_area, bg=SHELL_BG)
        footer.grid(row=4, column=0, sticky="ew", pady=(3, 0))
        self._label(
            footer,
            "Battleship Command · 9-agent AI dashboard · generated from results/",
            size=8,
            color=MUTED_COLOR,
            bg=SHELL_BG,
        ).pack(side="right")
        self._build_drawer()
        self._on_agent_change()
        self.root.bind("<Escape>", lambda _event: self._close_drawer())
        self.root.bind("<Control-z>", lambda _event: self._undo_last())

    def _build_sidebar(self, parent: Any) -> None:
        sidebar = tk.Frame(
            parent,
            bg=SIDEBAR_BG,
            width=74,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = tk.Frame(sidebar, bg=SIDEBAR_BG, width=54, height=64)
        brand.pack(pady=(8, 6))
        brand.pack_propagate(False)
        logo = load_ship_photo(self.root, height=54, variant="light")
        if logo is not None:
            self.ship_photos.append(logo)
            tk.Label(brand, image=logo, bg=SIDEBAR_BG).pack(expand=True)

        self._nav_canvases: dict[str, Any] = {}
        nav_specs = (
            ("overview", "Overview"),
            ("battle", "Battle"),
            ("agents", "Agents"),
            ("analytics", "Analytics"),
            ("settings", "Settings"),
        )
        for kind, title in nav_specs:
            canvas = tk.Canvas(
                sidebar,
                width=44,
                height=44,
                bg=SIDEBAR_BG,
                highlightthickness=0,
                cursor="hand2",
            )
            canvas.pack(pady=3)
            canvas.bind("<Button-1>", lambda _event, k=kind: self._on_nav(k))
            canvas.bind("<Enter>", lambda _event, k=kind: self._hover_nav(k, True))
            canvas.bind("<Leave>", lambda _event, k=kind: self._hover_nav(k, False))
            self._nav_canvases[kind] = canvas
            draw_nav_icon(canvas, kind, ICON_MUTED, kind == self._active_nav)
        self._nav_titles = {kind: title for kind, title in nav_specs}

        tk.Frame(sidebar, bg=SIDEBAR_BG).pack(fill="both", expand=True)
        avatar = tk.Canvas(
            sidebar,
            width=36,
            height=36,
            bg=SIDEBAR_BG,
            highlightthickness=0,
        )
        avatar.pack(pady=(0, 8))
        avatar.create_oval(1, 1, 35, 35, fill="#1e3a5f", outline="#3b82f6")
        avatar.create_text(
            18, 18, text="AI", fill=ACCENT_COLOR,
            font=(FONT_FAMILY, 8, "bold"),
        )

    def _hover_nav(self, kind: str, entering: bool) -> None:
        if kind == self._active_nav:
            return
        draw_nav_icon(
            self._nav_canvases[kind],
            kind,
            "#ffffff" if entering else ICON_MUTED,
            False,
        )

    def _set_active_nav(self, kind: str) -> None:
        self._active_nav = kind
        for name, canvas in self._nav_canvases.items():
            draw_nav_icon(canvas, name, ICON_MUTED, name == kind)

    def _subtitle_text(self) -> str:
        match = self.match
        seed = match.config.seed if match is not None else "—"
        enemy = match.config.enemy if match is not None else "—"
        mode = match.config.mode if match is not None else "A"
        label = match.agent_label if match is not None else "—"
        if self._drawer_open and self._active_nav == "settings":
            return (
                "Mission Control · agent, enemy, board and reveal probability "
                "— press New game"
            )
        if self._current_view == "agents":
            return (
                "Agent roster · nine syllabus agents + Human, then "
                "press New game to deploy"
            )
        if self._current_view == "battle":
            return f"Combat focus · seed {seed} · {label} vs {enemy} · Mode {mode}"
        if self._current_view == "analytics":
            return (
                f"Belief distribution & benchmarks · seed {seed} · "
                f"{label} vs {enemy} · Mode {mode}"
            )
        return f"Live engagement · seed {seed} · {label} vs {enemy}"

    def _refresh_header(self) -> None:
        if self._drawer_open and self._active_nav == "settings":
            title = "Settings"
        else:
            title = {
                "overview": "Overview",
                "battle": "Battle",
                "agents": "Agents",
                "analytics": "Analytics",
            }.get(self._current_view, "Overview")
        self.title_var.set(title)
        self.subtitle_var.set(self._subtitle_text())

    def _apply_view_layout(self, view: str) -> None:
        # Restore the full dashboard, then hide/focus sections per view.
        self._kpi_row.grid()
        self._main_row.grid()
        self._bottom_row.grid()
        self._engagement_card.grid()
        self._belief_card.grid()
        if hasattr(self, "agents_view"):
            self.agents_view.grid_remove()
        self._main_row.grid_columnconfigure(0, weight=8)
        self._main_row.grid_columnconfigure(1, weight=5)
        self.main_area.grid_rowconfigure(2, minsize=410, weight=0)
        self.main_area.grid_rowconfigure(3, minsize=180, weight=1)
        self.main_area.grid_rowconfigure(1, minsize=0)
        self._board_size = BOARD_SIZE
        if view == "agents":
            # Distinct agents page: roster, descriptions and mode explainer.
            self._kpi_row.grid_remove()
            self._main_row.grid_remove()
            self._bottom_row.grid_remove()
            self.agents_view.grid(
                row=1, column=0, rowspan=3, sticky="nsew"
            )
            self._update_agent_cards()
        elif view == "battle":
            # Focus on combat: full-width board + mission panel with an
            # enlarged board, analytics strip hidden.
            self._belief_card.grid_remove()
            self._bottom_row.grid_remove()
            self._main_row.grid_columnconfigure(0, weight=1)
            self._main_row.grid_columnconfigure(1, weight=0)
            self.main_area.grid_rowconfigure(2, minsize=410, weight=1)
            self.main_area.grid_rowconfigure(3, minsize=0, weight=0)
            self._board_size = 510
        elif view == "analytics":
            # Focus on analytics: swap the board out for a full-width belief
            # panel above the performance/outcomes/recent-turns strip.
            self._engagement_card.grid_remove()
            self._main_row.grid_columnconfigure(0, weight=0)
            self._main_row.grid_columnconfigure(1, weight=1)
        if hasattr(self, "board_canvas"):
            self.board_canvas.configure(
                width=self._board_size, height=self._board_size
            )
            self.board_x_labels.configure(width=self._board_size)
            self.board_y_labels.configure(height=self._board_size)
            if self.match is not None and view in ("overview", "battle"):
                self._draw_board()

    def _on_nav(self, kind: str) -> None:
        if kind == "settings":
            if self._drawer_open and self._active_nav == "settings":
                self._close_drawer()
            else:
                self._open_drawer()
                self._set_active_nav("settings")
                self._refresh_header()
            return
        if kind not in ("overview", "battle", "agents", "analytics"):
            return
        self._current_view = kind
        self._close_drawer()
        self._apply_view_layout(kind)
        self._set_active_nav(kind)
        self._refresh_header()
        if kind == "agents":
            self.agents_note_var.set(
                "Select an agent card below, then press New game in the top "
                "bar to deploy it."
            )
            return
        if kind == "battle" and self.match is not None and not self.match.done:
            if self.human:
                k = self.match.config.k
                self.info_var.set(
                    f"Human mode: click {k} cells on the board, then press Fire "
                    f"(selected {len(self.selected_cells)}/{k})."
                )
            else:
                self.info_var.set(
                    f"{self.match.agent_label} ready · press Step or Play to advance the engagement."
                )

    def _build_topbar(self) -> None:
        bar = tk.Frame(self.main_area, bg=SHELL_BG, height=50)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        bar.grid_propagate(False)
        bar.grid_columnconfigure(1, weight=1)

        title_box = tk.Frame(bar, bg=SHELL_BG)
        title_box.grid(row=0, column=0, sticky="w", padx=(2, 12))
        self._label(
            title_box,
            textvariable=self.title_var,
            size=19,
            bold=True,
            bg=SHELL_BG,
            pady=0,
        ).pack(anchor="w")
        self._label(
            title_box,
            textvariable=self.subtitle_var,
            size=8,
            color=MUTED_COLOR,
            bg=SHELL_BG,
            pady=0,
        ).pack(anchor="w")

        search_box = tk.Frame(
            bar,
            bg=INPUT_BG,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        search_box.grid(row=0, column=1, sticky="w", padx=(6, 12))
        self._label(
            search_box, "⌕", size=12, color=MUTED_COLOR, bg=INPUT_BG
        ).pack(side="left", padx=(9, 4))
        self.search_entry = tk.Entry(
            search_box,
            bg=INPUT_BG,
            fg=MUTED_COLOR,
            insertbackground=TEXT_COLOR,
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=(FONT_FAMILY, 9),
            width=42,
        )
        self.search_entry.pack(side="left", ipady=7, padx=(0, 10))
        self.search_entry.insert(0, "Search agents, enemies, runs…")
        self.search_entry.bind("<FocusIn>", self._on_search_focus_in)
        self.search_entry.bind("<FocusOut>", self._on_search_focus_out)
        self.search_entry.bind("<Return>", self._on_search)

        actions = tk.Frame(bar, bg=SHELL_BG)
        actions.grid(row=0, column=2, sticky="e")

        self.status_pill_frame = tk.Frame(
            actions,
            bg=ACCENT_SOFT,
            highlightbackground=ACCENT_COLOR,
            highlightthickness=1,
        )
        self.status_pill_frame.pack(side="left", padx=(0, 8))
        self.status_dot_lbl = self._label(
            self.status_pill_frame, "●", size=7, color=ACCENT_COLOR, bg=ACCENT_SOFT
        )
        self.status_dot_lbl.pack(side="left", padx=(10, 4), pady=5)
        self.status_text_lbl = self._label(
            self.status_pill_frame,
            textvariable=self.header_status_var,
            size=8,
            color=ACCENT_COLOR,
            bg=ACCENT_SOFT,
            bold=True,
        )
        self.status_text_lbl.pack(side="left", padx=(0, 10), pady=5)

        settings_btn = tk.Button(
            actions,
            text="⚙",
            command=self._toggle_drawer,
            bg=CARD_BG,
            activebackground=CARD_BG_ALT,
            fg=TEXT_SOFT,
            activeforeground=TEXT_COLOR,
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=("DejaVu Sans", 10),
            padx=8,
            pady=4,
        )
        settings_btn.pack(side="left", padx=(0, 8))

        self.new_game_btn = self._button(
            actions, "New game", self._new_game, kind="accent", padx=14, pady=6
        )
        self.new_game_btn.pack(side="left")

    def _on_search_focus_in(self, _event: Any = None) -> None:
        if self._search_placeholder:
            self.search_entry.delete(0, "end")
            self.search_entry.configure(fg=TEXT_COLOR)
            self._search_placeholder = False

    def _on_search_focus_out(self, _event: Any = None) -> None:
        if not self.search_entry.get().strip():
            self.search_entry.delete(0, "end")
            self.search_entry.insert(0, "Search agents, enemies, runs…")
            self.search_entry.configure(fg=MUTED_COLOR)
            self._search_placeholder = True

    def _on_search(self, _event: Any = None) -> str:
        query = self.search_entry.get().strip()
        if self._search_placeholder or not query:
            return "break"
        upper = query.upper()
        if upper in AGENTS or upper == "HUMAN":
            self.agent_var.set("Human" if upper == "HUMAN" else upper)
            self._on_agent_change()
            self._open_drawer()
            self.info_var.set(
                f"Agent set to {self.agent_var.get()} in Mission Control — press New game to apply."
            )
        elif upper in ENEMIES:
            self.enemy_var.set(upper)
            self._open_drawer()
            self.info_var.set(
                f"Enemy set to {upper} in Mission Control — press New game to apply."
            )
        else:
            self.info_var.set(f'Search: no agent or enemy matches "{query}".')
        return "break"

    def _build_kpis(self) -> None:
        row = tk.Frame(self.main_area, bg=SHELL_BG)
        row.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        self._kpi_row = row
        specs = (
            ("turn", "Turn", self.turn_var, self.turn_tag_var, self.turn_sub_var, ACCENT_COLOR),
            ("shells", "Shells fired", self.shells_var, self.shells_tag_var, self.shells_sub_var, BLUE_COLOR),
            ("hp", "Ship HP", self.hp_status_var, self.hp_tag_var, self.hp_sub_var, ORANGE_COLOR),
            ("entropy", "Belief entropy", self.entropy_var, self.entropy_tag_var, self.entropy_sub_var, PURPLE_COLOR),
        )
        for index, (key, caption, value_var, tag_var, sub_var, spark_color) in enumerate(specs):
            row.grid_columnconfigure(index, weight=1, uniform="kpi")
            card = tk.Frame(
                row,
                bg=CARD_BG,
                highlightbackground=CARD_BORDER,
                highlightthickness=1,
                height=78,
            )
            card.grid(
                row=0,
                column=index,
                sticky="nsew",
                padx=(0, 10) if index < len(specs) - 1 else 0,
            )
            card.grid_propagate(False)
            top = tk.Frame(card, bg=CARD_BG)
            top.pack(fill="x", padx=12, pady=(8, 0))
            self._label(
                top, caption, size=9, color=MUTED_COLOR, bg=CARD_BG
            ).pack(side="left")
            tag_lbl = tk.Label(
                top,
                textvariable=tag_var,
                bg=ACCENT_SOFT,
                fg=ACCENT_COLOR,
                font=(FONT_FAMILY, 7, "bold"),
                padx=6,
                pady=1,
            )
            tag_lbl.pack(side="right")
            self._tag_labels[key] = tag_lbl

            self._label(
                card,
                textvariable=value_var,
                size=19,
                bold=True,
                bg=CARD_BG,
            ).pack(anchor="w", padx=12, pady=(2, 0))
            self._label(
                card,
                textvariable=sub_var,
                size=8,
                color=MUTED_DARK,
                bg=CARD_BG,
            ).pack(anchor="w", padx=12, pady=(1, 0))

            spark = tk.Canvas(
                card,
                width=84,
                height=28,
                bg=CARD_BG,
                highlightthickness=0,
            )
            spark.place(relx=1.0, rely=1.0, x=-8, y=-6, anchor="se")
            spark.bind(
                "<Configure>",
                lambda _event, k=key: self._draw_sparkline(k),
            )
            self._spark_canvases[key] = spark

    def _build_main_row(self) -> None:
        row = tk.Frame(self.main_area, bg=SHELL_BG)
        row.grid(row=2, column=0, sticky="nsew", pady=(0, 8))
        row.grid_columnconfigure(0, weight=8)
        row.grid_columnconfigure(1, weight=5)
        row.grid_rowconfigure(0, weight=1)
        self._main_row = row

        engagement = self._card(row)
        engagement.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self._engagement_card = engagement
        self._build_engagement(engagement)

        belief = self._card(row)
        belief.grid(row=0, column=1, sticky="nsew")
        self._belief_card = belief
        self._build_belief(belief)

    def _build_engagement(self, card: Any) -> None:
        head, self.engagement_sub_lbl = self._card_heading(
            card,
            "Live engagement",
            "Shots and reveal contacts on the board",
        )
        seg = tk.Frame(
            head, bg=CARD_HEAD_BG, highlightbackground=BORDER_SOFT, highlightthickness=1
        )
        seg.pack(side="right", anchor="n", padx=(0, 2))
        lbl = tk.Label(
            seg,
            text="Mode A only",
            bg=ACCENT_SOFT,
            fg=ACCENT_COLOR,
            font=(FONT_FAMILY, 8),
            padx=8,
            pady=3,
        )
        lbl.pack(side="left", padx=1, pady=1)
        self._mode_seg_labels["A"] = lbl

        body = tk.Frame(card, bg=CARD_BG)
        body.pack(fill="both", expand=True, padx=16, pady=(2, 5))

        board_wrap = tk.Frame(body, bg=CARD_BG)
        board_wrap.pack(side="left", anchor="n")
        self.board_x_labels = tk.Canvas(
            board_wrap,
            width=BOARD_SIZE,
            height=10,
            bg=CARD_BG,
            highlightthickness=0,
        )
        self.board_y_labels = tk.Canvas(
            board_wrap,
            width=14,
            height=BOARD_SIZE,
            bg=CARD_BG,
            highlightthickness=0,
        )
        board_shell = tk.Frame(
            board_wrap,
            bg=BOARD_BG,
            highlightbackground=CARD_BORDER,
            highlightthickness=1,
        )
        self.board_canvas = tk.Canvas(
            board_shell,
            width=BOARD_SIZE,
            height=BOARD_SIZE,
            bg=BOARD_BG,
            highlightthickness=0,
        )
        self.board_canvas.pack(padx=1, pady=1)
        self.board_y_labels.grid(row=0, column=0, padx=(0, 2))
        board_shell.grid(row=0, column=1)
        self.board_x_labels.grid(row=1, column=1, pady=(1, 0))
        self.board_canvas.bind("<Button-1>", self._on_board_click)

        mission = tk.Frame(body, bg=CARD_BG)
        mission.pack(side="left", fill="both", expand=True, padx=(14, 0))
        self._build_mission_panel(mission)

    def _build_mission_panel(self, parent: Any) -> None:
        top = tk.Frame(parent, bg=CARD_BG)
        top.pack(fill="x")
        agent_box = tk.Frame(top, bg=CARD_BG)
        agent_box.pack(side="left", anchor="w")
        self._label(
            agent_box, "AGENT", size=7, color=MUTED_DARK, bg=CARD_BG
        ).pack(anchor="w")
        agent_row = tk.Frame(agent_box, bg=CARD_BG)
        agent_row.pack(anchor="w")
        self._label(
            agent_row,
            textvariable=self.mission_agent_var,
            size=19,
            bold=True,
            bg=CARD_BG,
        ).pack(side="left")
        self._label(
            agent_row,
            textvariable=self.mission_desc_var,
            size=8,
            color=MUTED_COLOR,
            bg=CARD_BG,
        ).pack(side="left", padx=(6, 0), pady=(5, 0))

        self.mission_status_pill = tk.Frame(
            top,
            bg=ACCENT_SOFT,
            highlightbackground=ACCENT_COLOR,
            highlightthickness=1,
        )
        self.mission_status_pill.pack(side="right", anchor="n")
        self.mission_status_dot = self._label(
            self.mission_status_pill, "●", size=6, color=ACCENT_COLOR, bg=ACCENT_SOFT
        )
        self.mission_status_dot.pack(side="left", padx=(8, 3), pady=4)
        self.mission_status_lbl = self._label(
            self.mission_status_pill,
            textvariable=self.mission_status_var,
            size=7,
            color=ACCENT_COLOR,
            bg=ACCENT_SOFT,
            bold=True,
        )
        self.mission_status_lbl.pack(side="left", padx=(0, 8), pady=4)

        what_box = tk.Frame(
            parent,
            bg=CARD_HEAD_BG,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        what_box.pack(fill="x", pady=(4, 0))
        self._label(
            what_box,
            "WHAT IS THIS AGENT DOING?",
            size=7,
            color=ACCENT_COLOR,
            bg=CARD_HEAD_BG,
            bold=True,
        ).pack(anchor="w", padx=8, pady=(5, 0))
        self._label(
            what_box,
            textvariable=self.mission_agent_help_var,
            size=8,
            color=MUTED_DARK,
            bg=CARD_HEAD_BG,
            wraplength=288,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=8, pady=(1, 5))

        metrics = tk.Frame(parent, bg=CARD_BG)
        metrics.pack(fill="x", pady=(5, 0))
        metrics.grid_columnconfigure(0, weight=1, uniform="metric")
        metrics.grid_columnconfigure(1, weight=1, uniform="metric")
        metric_specs = (
            ("ENEMY", self.enemy_metric_var),
            ("REVEAL PROB", self.reveal_metric_var),
            ("LAST DECISION", self.decision_metric_var),
            ("BELIEF STATES", self.states_metric_var),
        )
        for index, (caption, variable) in enumerate(metric_specs):
            row, col = divmod(index, 2)
            box = tk.Frame(
                metrics,
                bg=CARD_BG_ALT,
                highlightbackground=BORDER_SOFT,
                highlightthickness=1,
            )
            box.grid(
                row=row,
                column=col,
                sticky="nsew",
                padx=(0, 4) if col == 0 else (4, 0),
                pady=(0, 4),
            )
            self._label(
                box, caption, size=7, color=MUTED_DARK, bg=CARD_BG_ALT
            ).pack(anchor="w", padx=8, pady=(5, 0))
            self._label(
                box,
                textvariable=variable,
                size=9,
                bold=True,
                bg=CARD_BG_ALT,
            ).pack(anchor="w", padx=8, pady=(1, 5))

        self.ship_caption_var = tk.StringVar(value="EVADING SHIP · HIDDEN")
        self.ship_visual_canvas = tk.Canvas(
            parent,
            height=64,
            bg=CARD_BG_ALT,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        self.ship_visual_canvas.pack(fill="x", pady=(4, 0))
        self.ship_visual_canvas.bind(
            "<Configure>", lambda _event: self._draw_ship_visual()
        )

        foot = tk.Frame(parent, bg=CARD_BG)
        foot.pack(fill="x", pady=(6, 0))
        salvo_box = tk.Frame(foot, bg=CARD_BG)
        salvo_box.pack(side="left")
        self._label(salvo_box, "Salvo ", size=8, color=MUTED_DARK, bg=CARD_BG).pack(
            side="left"
        )
        self._label(
            salvo_box,
            textvariable=self.foot_salvo_var,
            size=8,
            color=TEXT_SOFT,
            bg=CARD_BG,
            bold=True,
        ).pack(side="left")
        turn_box = tk.Frame(foot, bg=CARD_BG)
        turn_box.pack(side="right")
        self._label(turn_box, "Turn ", size=8, color=MUTED_DARK, bg=CARD_BG).pack(
            side="left"
        )
        self._label(
            turn_box,
            textvariable=self.foot_turn_var,
            size=8,
            color=TEXT_SOFT,
            bg=CARD_BG,
            bold=True,
        ).pack(side="left")
        hp_box = tk.Frame(foot, bg=CARD_BG)
        hp_box.pack(side="right", padx=(0, 10))
        self._label(hp_box, "HP ", size=8, color=MUTED_DARK, bg=CARD_BG).pack(
            side="left"
        )
        self._label(
            hp_box,
            textvariable=self.foot_hp_var,
            size=8,
            color=TEXT_SOFT,
            bg=CARD_BG,
            bold=True,
        ).pack(side="left")

        controls = tk.Frame(parent, bg=CARD_BG)
        controls.pack(fill="x", pady=(6, 0))
        for index in range(5):
            controls.grid_columnconfigure(index, weight=1, uniform="mission_btn")
        self.reset_btn = self._button(
            controls, "Reset", self._reset_game, kind="dark", padx=3, pady=4
        )
        self.reset_btn.grid(row=0, column=0, sticky="ew", padx=(0, 2))
        self.undo_btn = self._button(
            controls, "Undo", self._undo_last, kind="dark", padx=3, pady=4
        )
        self.undo_btn.grid(row=0, column=1, sticky="ew", padx=2)
        self.step_btn = self._button(
            controls, "Step", self._step_once, kind="dark", padx=3, pady=4
        )
        self.step_btn.grid(row=0, column=2, sticky="ew", padx=2)
        self.play_btn = self._button(
            controls, "Play", self._toggle_play, kind="soft", padx=3, pady=4
        )
        self.play_btn.grid(row=0, column=3, sticky="ew", padx=2)
        self.fire_btn = self._button(
            controls, "Fire", self._fire_selected, kind="fire", padx=3, pady=4
        )
        self.fire_btn.grid(row=0, column=4, sticky="ew", padx=(2, 0))

        self._label(
            parent,
            textvariable=self.info_var,
            size=8,
            color=MUTED_COLOR,
            bg=CARD_BG,
            wraplength=310, height=2,
            justify="left",
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

    def _build_belief(self, card: Any) -> None:
        head, _ = self._card_heading(
            card, "Belief heatmap", "Marginal probability a cell holds the ship"
        )
        stat = tk.Frame(head, bg=CARD_BG)
        stat.pack(side="right", anchor="n")
        self._label(
            stat, textvariable=self.heat_max_var, size=15, bold=True, bg=CARD_BG
        ).pack(side="left")
        self._label(
            stat, "max p", size=7, color=MUTED_DARK, bg=CARD_BG
        ).pack(side="left", padx=(5, 0), pady=(4, 0))

        body = tk.Frame(card, bg=CARD_BG)
        body.pack(fill="x", padx=16, pady=(6, 4))
        heat_wrap = tk.Frame(body, bg=CARD_BG)
        heat_wrap.pack(side="left", anchor="nw")
        self.heat_x_labels = tk.Canvas(
            heat_wrap,
            width=HEAT_SIZE,
            height=10,
            bg=CARD_BG,
            highlightthickness=0,
        )
        self.heat_y_labels = tk.Canvas(
            heat_wrap,
            width=12,
            height=HEAT_SIZE,
            bg=CARD_BG,
            highlightthickness=0,
        )
        heat_shell = tk.Frame(
            heat_wrap,
            bg=BOARD_BG,
            highlightbackground=CARD_BORDER,
            highlightthickness=1,
        )
        self.heat_canvas = tk.Canvas(
            heat_shell,
            width=HEAT_SIZE,
            height=HEAT_SIZE,
            bg=BOARD_BG,
            highlightthickness=0,
        )
        self.heat_canvas.pack(padx=1, pady=1)
        self.heat_y_labels.grid(row=0, column=0, padx=(0, 2))
        heat_shell.grid(row=0, column=1)
        self.heat_x_labels.grid(row=1, column=1, pady=(2, 0))

        legend = tk.Frame(body, bg=CARD_BG)
        legend.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self._label(
            legend, "PROBABILITY", size=7, color=MUTED_COLOR, bg=CARD_BG
        ).pack(anchor="w")
        gradient = tk.Canvas(
            legend, width=108, height=8, bg=CARD_BG, highlightthickness=0
        )
        gradient.pack(anchor="w", fill="x", pady=(4, 2))
        gradient.bind("<Configure>", lambda _event: self._draw_heat_gradient())
        self.heat_gradient_canvas = gradient
        scale = tk.Frame(legend, bg=CARD_BG)
        scale.pack(fill="x")
        self._label(scale, "0", size=7, color=MUTED_DARK, bg=CARD_BG).pack(
            side="left"
        )
        self._label(
            scale,
            textvariable=self.legend_scale_hi_var,
            size=7,
            color=MUTED_DARK,
            bg=CARD_BG,
        ).pack(side="right")

        note = tk.Frame(
            legend,
            bg=CARD_HEAD_BG,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        note.pack(fill="x", pady=(6, 4))
        self._label(
            note,
            textvariable=self.legend_note_var,
            size=7,
            color=MUTED_COLOR,
            bg=CARD_HEAD_BG,
            wraplength=122, height=5,
            justify="left",
        ).pack(anchor="w", padx=4, pady=5)

        note2 = tk.Frame(
            legend,
            bg=CARD_HEAD_BG,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        note2.pack(fill="x", pady=(0, 5))
        self._label(
            note2,
            "Symbols: amber frame = reveal · red fill = hit · grey dot = miss",
            size=7,
            color=MUTED_DARK,
            bg=CARD_HEAD_BG,
            wraplength=104,
            justify="left",
        ).pack(anchor="w", padx=4, pady=4)

        checks = tk.Frame(legend, bg=CARD_BG)
        checks.pack(fill="x")
        self._checkbutton(
            checks,
            "Heatmap",
            self.show_belief_var,
            command=self._draw_heatmap,
            bg=CARD_BG,
        ).pack(anchor="w")
        self._checkbutton(
            checks,
            "Reveal ship",
            self.show_ship_var,
            command=self._draw_board,
            bg=CARD_BG,
        ).pack(anchor="w")

        self._checkbutton(
            checks,
            "Show previous shots",
            self.show_history_var,
            command=self._draw_board,
            bg=CARD_BG,
        ).pack(anchor="w")

        entropy_box = tk.Frame(card, bg=CARD_BG)
        entropy_box.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        mini_head = tk.Frame(entropy_box, bg=CARD_BG)
        mini_head.pack(fill="x")
        self._label(
            mini_head,
            "ENTROPY OVER TURNS",
            size=7,
            color=MUTED_COLOR,
            bg=CARD_BG,
        ).pack(side="left")
        self._label(
            mini_head,
            textvariable=self.entropy_mini_var,
            size=8,
            color=ACCENT_COLOR,
            bg=CARD_BG,
            bold=True,
        ).pack(side="right")
        canvas = tk.Canvas(
            entropy_box,
            height=48,
            bg=CARD_BG,
            highlightthickness=0,
        )
        canvas.pack(fill="both", expand=True, pady=(2, 0))
        canvas.bind("<Configure>", lambda _event: self._draw_entropy_chart())
        self._entropy_canvas = canvas

    def _build_bottom_row(self) -> None:
        row = tk.Frame(self.main_area, bg=SHELL_BG)
        row.grid(row=3, column=0, sticky="nsew")
        self._bottom_row = row
        for column, weight in enumerate((40, 28, 32)):
            row.grid_columnconfigure(column, weight=weight, uniform="analytics")
        row.grid_rowconfigure(0, weight=1)

        performance = self._card(row)
        performance.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        perf_head, self.perf_sub_lbl = self._card_heading(
            performance, "Agent performance", "Mean shells to sink"
        )
        seg = tk.Frame(
            perf_head,
            bg=CARD_HEAD_BG,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        seg.pack(side="right", anchor="n", padx=(0, 2))
        for metric, caption in (("shells", "Shells"), ("turns", "Turns")):
            lbl = tk.Label(
                seg,
                text=caption,
                bg=CARD_HEAD_BG,
                fg=MUTED_COLOR,
                font=(FONT_FAMILY, 8),
                padx=8,
                pady=3,
                cursor="hand2",
            )
            lbl.pack(side="left", padx=1, pady=1)
            lbl.bind("<Button-1>", lambda _event, m=metric: self._set_perf_metric(m))
            self._perf_seg_labels[metric] = lbl
        self._perf_canvas = tk.Canvas(
            performance, bg=CARD_BG, width=1, height=144, highlightthickness=0
        )
        self._perf_canvas.pack(
            fill="both", expand=True, padx=14, pady=(5, 5)
        )
        self._perf_canvas.bind(
            "<Configure>", lambda _event: self._draw_performance()
        )

        outcomes = self._card(row)
        outcomes.grid(row=0, column=1, sticky="nsew", padx=(0, 10))
        _, self.outcomes_sub_lbl = self._card_heading(
            outcomes, "Salvo outcomes", "Current run · 0 shells"
        )
        outcomes_body = tk.Frame(outcomes, bg=CARD_BG)
        outcomes_body.pack(fill="both", expand=True, padx=14, pady=(6, 8))
        outcomes_body.grid_columnconfigure(1, weight=1)
        self.donut_canvas = tk.Canvas(
            outcomes_body,
            width=104,
            height=104,
            bg=CARD_BG,
            highlightthickness=0,
        )
        self.donut_canvas.grid(row=0, column=0, padx=(0, 10))
        outcome_list = tk.Frame(outcomes_body, bg=CARD_BG)
        outcome_list.grid(row=0, column=1, sticky="ew")
        outcome_rows = (
            ("Misses", ACCENT_COLOR, self.outcome_miss_var),
            ("Hits", ORANGE_COLOR, self.outcome_hit_var),
            ("Reveals", PURPLE_COLOR, self.outcome_reveal_var),
        )
        for caption, color, variable in outcome_rows:
            item = tk.Frame(outcome_list, bg=CARD_BG)
            item.pack(fill="x", pady=2)
            self._label(
                item, "■", size=8, color=color, bg=CARD_BG
            ).pack(side="left")
            self._label(
                item, caption, size=8, color=MUTED_COLOR, bg=CARD_BG
            ).pack(side="left", padx=(6, 0))
            self._label(
                item,
                textvariable=variable,
                size=8,
                bold=True,
                color=TEXT_SOFT,
                bg=CARD_BG,
            ).pack(side="right")

        log = self._card(row)
        log.grid(row=0, column=2, sticky="nsew")
        self._card_heading(log, "Recent turns", "Observation stream")
        self.log_list = tk.Frame(log, bg=CARD_BG)
        self.log_list.pack(fill="both", expand=True, padx=14, pady=(5, 4))
        # Reserve all four entries even when the match has just started.
        self._log_rows = []
        self.log_list.grid_columnconfigure(1, weight=1)
        for i in range(4):
            dot = self._label(self.log_list, size=8, width=2)
            title = self._label(self.log_list, size=7, width=1, anchor="w", pady=0)
            detail = self._label(self.log_list, size=7, width=1, anchor="w", pady=0, color=MUTED_DARK)
            stamp = self._label(self.log_list, size=7, width=8, anchor="e", color=MUTED_DARK)
            dot.grid(row=2*i, column=0)
            title.grid(row=2*i, column=1, sticky="ew")
            detail.grid(row=2*i+1, column=1, columnspan=2, sticky="ew")
            stamp.grid(row=2*i, column=2)
            self._log_rows.append((dot, title, detail, stamp))


    def _build_agents_view(self) -> None:
        view = tk.Frame(self.main_area, bg=SHELL_BG)
        view.grid(row=1, column=0, rowspan=3, sticky="nsew")
        view.grid_remove()
        self.agents_view = view

        header = tk.Frame(view, bg=SHELL_BG)
        header.pack(fill="x", pady=(0, 8))
        self._label(
            header, "Agent roster", size=14, bold=True, bg=SHELL_BG
        ).pack(side="left")
        self._label(
            header,
            "  Nine syllabus agents + Human — pick one, then press New game",
            size=8,
            color=MUTED_COLOR,
            bg=SHELL_BG,
        ).pack(side="left", pady=(4, 0))

        note = self._label(
            view,
            textvariable=self.agents_note_var,
            size=8,
            color=MUTED_COLOR,
            bg=SHELL_BG,
        )
        note.pack(side="bottom", anchor="w", pady=(4, 0))

        grid = tk.Frame(view, bg=SHELL_BG)
        grid.pack(fill="both", expand=True)
        for col in range(4):
            grid.grid_columnconfigure(col, weight=1, uniform="agent_col")
        for row in range(3):
            grid.grid_rowconfigure(row, weight=1, uniform="agent_row")

        self._agent_cards: dict[str, tuple[Any, Any]] = {}
        agent_keys = list(AGENTS) + ["Human"]
        for index, key in enumerate(agent_keys):
            row, col = divmod(index, 4)
            card = tk.Frame(
                grid,
                bg=CARD_BG,
                highlightbackground=CARD_BORDER,
                highlightthickness=1,
            )
            card.grid(
                row=row,
                column=col,
                sticky="nsew",
                padx=(0, 8) if col < 3 else 0,
                pady=(0, 8),
            )
            inner = tk.Frame(card, bg=CARD_BG)
            inner.pack(fill="both", expand=True, padx=12, pady=10)
            top = tk.Frame(inner, bg=CARD_BG)
            top.pack(fill="x")
            if key == "Human":
                badge_text, badge_bg, badge_fg = "MANUAL", BLUE_SOFT, BLUE_COLOR
            else:
                badge_text = AGENT_WEEKS.get(key, "SYLLABUS")
                badge_bg, badge_fg = BLUE_SOFT, BLUE_COLOR
            tk.Label(
                top,
                text=badge_text,
                bg=badge_bg,
                fg=badge_fg,
                font=(FONT_FAMILY, 7, "bold"),
                padx=5,
                pady=1,
            ).pack(side="left")
            active_lbl = tk.Label(
                top,
                text="",
                bg=CARD_BG,
                fg=ACCENT_COLOR,
                font=(FONT_FAMILY, 7, "bold"),
            )
            active_lbl.pack(side="right")
            self._label(
                inner,
                AGENT_NAMES.get(key, "Human · manual control"),
                size=10,
                bold=True,
                bg=CARD_BG,
            ).pack(anchor="w", pady=(7, 0))
            if key in AGENT_TOPICS:
                self._label(
                    inner,
                    AGENT_TOPICS[key],
                    size=8,
                    color=ACCENT_COLOR,
                    bg=CARD_BG,
                    bold=True,
                ).pack(anchor="w", pady=(1, 0))
            self._label(
                inner,
                AGENT_HELP[key],
                size=8,
                color=MUTED_COLOR,
                bg=CARD_BG,
                wraplength=235,
                justify="left",
            ).pack(anchor="w", pady=(4, 0))
            btn_row = tk.Frame(inner, bg=CARD_BG)
            btn_row.pack(side="bottom", fill="x", pady=(6, 0))
            self._button(
                btn_row,
                "Select",
                lambda k=key: self._select_agent_from_card(k),
                kind="soft",
                padx=9,
                pady=3,
            ).pack(side="left")
            self._agent_cards[key] = (card, active_lbl)

        # Mode explainer card in the last grid cell.
        mode_card = tk.Frame(
            grid,
            bg=CARD_BG,
            highlightbackground=CARD_BORDER,
            highlightthickness=1,
        )
        mode_card.grid(row=2, column=2, columnspan=2, sticky="nsew")
        inner = tk.Frame(mode_card, bg=CARD_BG)
        inner.pack(fill="both", expand=True, padx=12, pady=10)
        tk.Label(
            inner,
            text="MODE A ONLY",
            bg=BLUE_SOFT,
            fg=BLUE_COLOR,
            font=(FONT_FAMILY, 7, "bold"),
            padx=5,
            pady=1,
        ).pack(anchor="w")
        self._label(
            inner, "Mode A", size=10, bold=True, bg=CARD_BG
        ).pack(anchor="w", pady=(7, 0))
        self._label(
            inner,
            MODE_A_DETAIL,
            size=8,
            color=MUTED_COLOR,
            bg=CARD_BG,
            wraplength=235,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))
        self._label(
            inner,
            "Reveal probability is editable in Settings → "
            "Reveal probability (e.g. 1/30, 0.1, 0).",
            size=7,
            color=MUTED_DARK,
            bg=CARD_BG,
            wraplength=235,
            justify="left",
        ).pack(anchor="w", pady=(8, 0))

    def _build_drawer(self) -> None:
        self.drawer = tk.Frame(
            self.main_area,
            bg=CARD_HEAD_BG,
            highlightbackground=CARD_BORDER,
            highlightthickness=1,
        )
        head = tk.Frame(self.drawer, bg=CARD_HEAD_BG)
        head.pack(fill="x", padx=14, pady=(12, 2))
        title_box = tk.Frame(head, bg=CARD_HEAD_BG)
        title_box.pack(side="left")
        self._label(
            title_box, "Mission control", size=13, bold=True, bg=CARD_HEAD_BG
        ).pack(anchor="w")
        self._label(
            title_box,
            "Mode A · edit settings and press New game",
            size=7,
            color=MUTED_COLOR,
            bg=CARD_HEAD_BG,
        ).pack(anchor="w", pady=(2, 0))
        close_btn = tk.Button(
            head,
            text="×",
            command=self._close_drawer,
            bg=CARD_HEAD_BG,
            activebackground=CARD_BORDER,
            fg=MUTED_COLOR,
            activeforeground=TEXT_COLOR,
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            font=(FONT_FAMILY, 14),
            padx=6,
        )
        close_btn.pack(side="right", anchor="n")

        divider = tk.Frame(self.drawer, bg=CARD_BORDER, height=1)
        divider.pack(fill="x", padx=14, pady=(6, 0))

        grid = tk.Frame(self.drawer, bg=CARD_HEAD_BG)
        grid.pack(fill="x", padx=14, pady=(8, 4))
        grid.grid_columnconfigure(0, weight=1, uniform="drawer_col")
        grid.grid_columnconfigure(1, weight=1, uniform="drawer_col")

        def field(col: int, row: int, caption: str, factory: Any) -> Any:
            box = tk.Frame(grid, bg=CARD_HEAD_BG)
            box.grid(
                row=row,
                column=col,
                sticky="ew",
                padx=(0, 6) if col == 0 else (6, 0),
                pady=3,
            )
            self._label(
                box, caption, size=7, color=MUTED_COLOR, bg=CARD_HEAD_BG
            ).pack(anchor="w")
            widget = factory(box)
            widget.pack(fill="x", pady=(2, 0))
            return widget

        self.agent_combo = field(
            0,
            0,
            "Agent",
            lambda parent: ttk.Combobox(
                parent,
                textvariable=self.agent_var,
                values=list(AGENTS) + ["Human"],
                state="readonly",
                width=14,
                style="Dark.TCombobox",
            ),
        )
        self.agent_combo.bind("<<ComboboxSelected>>", self._on_agent_change)
        self.assumed_combo = field(
            1,
            0,
            "Assumed model",
            lambda parent: ttk.Combobox(
                parent,
                textvariable=self.assumed_var,
                values=["auto"] + list(ENEMIES),
                state="readonly",
                width=14,
                style="Dark.TCombobox",
            ),
        )
        self.enemy_combo = field(
            0,
            1,
            "Enemy",
            lambda parent: ttk.Combobox(
                parent,
                textvariable=self.enemy_var,
                values=list(ENEMIES),
                state="readonly",
                width=14,
                style="Dark.TCombobox",
            ),
        )
        self.mode_fixed_label = field(
            1,
            1,
            "Mode",
            lambda parent: tk.Label(
                parent,
                text="A · Mode A only",
                bg=INPUT_BG,
                fg=ACCENT_COLOR,
                font=(FONT_FAMILY, 9, "bold"),
                anchor="w",
                padx=6,
                pady=4,
            ),
        )
        field(
            0,
            2,
            "Salvo k",
            lambda parent: ttk.Spinbox(
                parent,
                from_=1,
                to=12,
                textvariable=self.k_var,
                width=8,
                style="Dark.TSpinbox",
            ),
        )
        field(
            1,
            2,
            "Board n",
            lambda parent: ttk.Spinbox(
                parent,
                from_=4,
                to=20,
                textvariable=self.n_var,
                width=8,
                style="Dark.TSpinbox",
            ),
        )
        field(
            0,
            3,
            "Ship HP",
            lambda parent: ttk.Spinbox(
                parent,
                from_=1,
                to=10,
                textvariable=self.hp_var,
                width=8,
                style="Dark.TSpinbox",
            ),
        )
        field(
            1,
            3,
            "Seed",
            lambda parent: ttk.Spinbox(
                parent,
                from_=0,
                to=999999999,
                increment=1,
                textvariable=self.seed_var,
                width=12,
                style="Dark.TSpinbox",
            ),
        )
        self.reveal_entry = field(
            0,
            4,
            "Reveal probability",
            lambda parent: self._dark_entry(parent, self.reveal_var),
        )
        field(
            1,
            4,
            "Probability format",
            lambda parent: self._label(
                parent,
                "1/30 · 0.1 · 0",
                size=8,
                color=MUTED_COLOR,
                bg=CARD_HEAD_BG,
                anchor="w",
                pady=4,
            ),
        )
        field(
            0,
            5,
            "Max turns",
            lambda parent: ttk.Spinbox(
                parent,
                from_=1,
                to=999,
                textvariable=self.max_turns_var,
                width=8,
                style="Dark.TSpinbox",
            ),
        )
        self.method_combo = field(
            1,
            5,
            "Agent method",
            lambda parent: ttk.Combobox(
                parent,
                textvariable=self.method_var,
                values=list(AGENT_METHODS.get(self.agent_var.get(), ())),
                state="readonly",
                width=14,
                style="Dark.TCombobox",
            ),
        )

        help_box = tk.Frame(
            grid,
            bg=CARD_BG_ALT,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        help_box.grid(
            row=6, column=0, columnspan=2, sticky="ew", pady=(6, 0)
        )
        self._label(
            help_box, "SELECTED AGENT", size=7, color=MUTED_DARK, bg=CARD_BG_ALT
        ).pack(anchor="w", padx=8, pady=(5, 0))
        self._label(
            help_box,
            textvariable=self.drawer_agent_help_var,
            size=7,
            color=TEXT_SOFT,
            bg=CARD_BG_ALT,
            wraplength=330,
            justify="left",
        ).pack(anchor="w", padx=8, pady=(1, 3))
        self._label(
            help_box, "MODE A ONLY", size=7, color=MUTED_DARK, bg=CARD_BG_ALT
        ).pack(anchor="w", padx=8, pady=(2, 0))
        self._label(
            help_box,
            "Hit/miss flags every salvo + rare pre-move reveal.\n"
            "Reveal probability sets the chance each salvo reveals the "
            "ship (default 1/30).",
            size=7,
            color=MUTED_COLOR,
            bg=CARD_BG_ALT,
            wraplength=330,
            justify="left",
        ).pack(anchor="w", padx=8, pady=(1, 5))

        checks = tk.Frame(grid, bg=CARD_HEAD_BG)
        checks.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self._checkbutton(
            checks,
            "Allow backward",
            self.backward_var,
            bg=CARD_HEAD_BG,
        ).pack(side="left", padx=(0, 10))
        self._checkbutton(
            checks,
            "Reveal ship",
            self.show_ship_var,
            command=self._draw_board,
            bg=CARD_HEAD_BG,
        ).pack(side="left", padx=(0, 10))
        self._checkbutton(
            checks,
            "Heatmap",
            self.show_belief_var,
            command=self._draw_heatmap,
            bg=CARD_HEAD_BG,
        ).pack(side="left")

        speed_box = tk.Frame(grid, bg=CARD_HEAD_BG)
        speed_box.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        speed_head = tk.Frame(speed_box, bg=CARD_HEAD_BG)
        speed_head.pack(fill="x")
        self._label(
            speed_head, "Playback speed", size=7, color=MUTED_COLOR, bg=CARD_HEAD_BG
        ).pack(side="left")
        self._label(
            speed_head,
            textvariable=self.speed_label_var,
            size=7,
            color=ACCENT_COLOR,
            bg=CARD_HEAD_BG,
            bold=True,
        ).pack(side="right")
        ttk.Scale(
            speed_box,
            from_=30.0,
            to=800.0,
            variable=self.speed_var,
            orient="horizontal",
            style="Dark.Horizontal.TScale",
            command=self._on_speed_change,
        ).pack(fill="x", pady=(3, 0))

        actions = tk.Frame(self.drawer, bg=CARD_HEAD_BG)
        actions.pack(fill="x", padx=14, pady=(10, 4))
        self._button(
            actions, "New game", self._new_game, kind="accent", padx=12, pady=6
        ).pack(side="left", padx=(0, 6))
        self._button(
            actions, "Reset", self._reset_game, kind="dark", padx=10, pady=6
        ).pack(side="left", padx=(0, 6))
        self._button(
            actions, "Undo", self._undo_last, kind="dark", padx=10, pady=6
        ).pack(side="left", padx=(0, 6))
        self._button(
            actions, "Step", self._step_once, kind="dark", padx=10, pady=6
        ).pack(side="left", padx=(0, 6))
        self._button(
            actions, "Play / Pause", self._toggle_play, kind="soft", padx=10, pady=6
        ).pack(side="left")

        status_box = tk.Frame(
            self.drawer,
            bg=CARD_BG_ALT,
            highlightbackground=BORDER_SOFT,
            highlightthickness=1,
        )
        status_box.pack(fill="x", padx=14, pady=(8, 4))
        self._label(
            status_box, "GAME STATUS", size=7, color=MUTED_DARK, bg=CARD_BG_ALT
        ).pack(anchor="w", padx=8, pady=(5, 0))
        self._label(
            status_box,
            textvariable=self.outcome_var,
            size=8,
            color=TEXT_SOFT,
            bg=CARD_BG_ALT,
            wraplength=340,
            justify="left",
        ).pack(anchor="w", padx=8, pady=(1, 6))

        self._label(
            self.drawer,
            "Human mode: choose Agent = Human, press New game, click k cells on "
            "the board, then Fire.  Esc closes this drawer.",
            size=7,
            color=MUTED_DARK,
            bg=CARD_HEAD_BG,
            wraplength=340,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(2, 10))

    def _dark_entry(self, parent: Any, variable: Any) -> Any:
        return tk.Entry(
            parent,
            textvariable=variable,
            bg=INPUT_BG,
            fg=TEXT_COLOR,
            insertbackground=TEXT_COLOR,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=CARD_BORDER,
            highlightcolor=BLUE_COLOR,
            font=(FONT_FAMILY, 9),
        )

    def _open_drawer(self) -> None:
        if self._drawer_open:
            return
        self._drawer_open = True
        self.drawer.place(
            relx=1.0, y=0, x=0, anchor="ne", width=392, relheight=1.0
        )
        self.drawer.lift()

    def _close_drawer(self) -> None:
        if not self._drawer_open:
            return
        self._drawer_open = False
        self.drawer.place_forget()
        if self._active_nav in ("agents", "settings"):
            self._set_active_nav(self._current_view)
            self._refresh_header()

    def _toggle_drawer(self) -> None:
        if self._drawer_open:
            self._close_drawer()
        else:
            self._set_active_nav("settings")
            self._open_drawer()
            self._refresh_header()

    # -- helpers: settings ---------------------------------------------------
    def _update_agent_dependent_widgets(self) -> None:
        agent = self.agent_var.get().strip()
        supports_assumed = agent == "HMM"
        self.assumed_combo.configure(
            state="readonly" if supports_assumed else "disabled"
        )
        methods = AGENT_METHODS.get(agent, ())
        if hasattr(self, "method_combo"):
            self.method_combo.configure(
                values=list(methods),
                state="readonly" if methods else "disabled",
            )
        current = self.method_var.get().strip().lower()
        if methods:
            if current not in methods:
                self.method_var.set(DEFAULT_METHODS.get(agent, methods[0]))
        else:
            self.method_var.set("")

    def _update_agent_cards(self) -> None:
        selected = self.agent_var.get().strip()
        for key, (card, active_lbl) in getattr(self, "_agent_cards", {}).items():
            active = key == selected
            card.configure(
                highlightbackground=ACCENT_COLOR if active else CARD_BORDER,
                highlightthickness=2 if active else 1,
            )
            active_lbl.configure(text="● ACTIVE" if active else "")

    def _select_agent_from_card(self, key: str) -> None:
        self.agent_var.set(key)
        self._on_agent_change()
        self.agents_note_var.set(
            f"{key} selected — press New game in the top bar to deploy it "
            "with the current Mission Control settings."
        )

    def _on_agent_change(self, _event: Any = None) -> None:
        self._update_agent_dependent_widgets()
        selected = self.agent_var.get().strip()
        self.drawer_agent_help_var.set(AGENT_HELP.get(selected, ""))
        self._update_agent_cards()

    def _on_speed_change(self, _value: Any = None) -> None:
        try:
            delay = int(float(self.speed_var.get()))
        except (TypeError, ValueError):
            delay = 250
        self.speed_label_var.set(f"{delay} ms / turn")

    def _set_perf_metric(self, metric: str) -> None:
        if metric not in ("shells", "turns"):
            return
        self._perf_metric = metric
        for key, label in self._perf_seg_labels.items():
            active = key == metric
            label.configure(
                bg=ACCENT_SOFT if active else CARD_HEAD_BG,
                fg=ACCENT_COLOR if active else MUTED_COLOR,
            )
        self._draw_performance()

    def _read_config(self) -> tuple[Config, bool]:
        """Validate controls and build the immutable Config (no game logic)."""
        agent_choice = self.agent_var.get().strip()
        human = agent_choice == "Human"
        agent = "HMM" if human else agent_choice

        def read_int(var: Any, name: str, minimum: int) -> int:
            text = str(var.get()).strip()
            try:
                value = int(text)
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer") from exc
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
            return value

        n = read_int(self.n_var, "n", 4)
        k = read_int(self.k_var, "k", 1)
        if k > n * n:
            raise ValueError("k must be <= n*n")
        ship_hp = read_int(self.hp_var, "ship_hp", 1)
        seed = read_int(self.seed_var, "seed", 0)
        max_turns = read_int(self.max_turns_var, "max_turns", 1)
        reveal_p = parse_probability(self.reveal_var.get())

        assumed_text = self.assumed_var.get().strip()
        assumed_enemy: str | None = None
        if agent == "HMM" and assumed_text not in ("", "auto"):
            assumed_enemy = assumed_text
        method = self.method_var.get().strip().lower()

        cfg = Config(
            n=n,
            k=k,
            ship_hp=ship_hp,
            max_turns=max_turns,
            mode="A",
            reveal_p=reveal_p,
            allow_backward=bool(self.backward_var.get()),
            agent=agent,
            enemy=self.enemy_var.get(),
            assumed_enemy=assumed_enemy,
            agent_method=method,
            seed=seed,
        )
        return cfg, human

    # -- game actions (delegate everything to Match) -------------------------
    def _new_game(self) -> None:
        self._stop_playing()
        try:
            cfg, human = self._read_config()
        except (ValueError, TypeError) as exc:
            self.info_var.set(f"Invalid settings: {exc}")
            try:
                self.root.bell()
            except Exception:
                pass
            return
        self.human = human
        self.selected_cells = []
        self._undo_stack.clear()
        self.match = Match(cfg, seed=cfg.seed, game_index=0, human=human)
        self._refresh_all()

    def _reset_game(self) -> None:
        self._stop_playing()
        if self.match is None:
            self._new_game()
            return
        cfg = self.match.config
        self.selected_cells = []
        self._undo_stack.clear()
        # Reset restarts the current game with the same config, seed and mode.
        self.match = Match(cfg, seed=cfg.seed, game_index=0, human=self.human)
        self._refresh_all()

    def _push_undo(self) -> None:
        if self.match is None:
            return
        # Share the read-only transition tables; copy only mutable state.
        tables = self.match.tables
        snapshot = copy.deepcopy(self.match, {id(tables): tables})
        self._undo_stack.append((snapshot, list(self.selected_cells)))
        if len(self._undo_stack) > 64:
            del self._undo_stack[0]

    def _undo_last(self) -> None:
        self._stop_playing()
        if not self._undo_stack:
            self.info_var.set("Nothing to undo — no turns have been played yet.")
            return
        match, selected_cells = self._undo_stack.pop()
        self.match = match
        self.human = bool(match.human)
        self.selected_cells = list(selected_cells)
        self._refresh_all()
        self.info_var.set(
            f"Undid last turn — back to turn {match.turns} / "
            f"{match.config.max_turns}."
        )

    def _step_once(self) -> None:
        if self.match is None or self.match.done:
            return
        if self.human:
            self._fire_selected()
            return
        self._push_undo()
        self._refresh_all(self.match.step())

    def _fire_selected(self) -> None:
        if self.match is None or self.match.done or not self.human:
            return
        k = self.match.config.k
        if len(self.selected_cells) != k:
            self.info_var.set(
                f"Select exactly {k} cells on the board first "
                f"(selected {len(self.selected_cells)}/{k})."
            )
            return
        salvo = sorted(self.selected_cells)
        self._push_undo()
        self.selected_cells = []
        self._refresh_all(self.match.step(salvo=salvo))

    # -- play / pause loop (non-blocking Tk after) ---------------------------
    def _cancel_after(self) -> None:
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _stop_playing(self) -> None:
        self.playing = False
        self._cancel_after()
        if hasattr(self, "play_btn"):
            self._update_button_states()

    def _toggle_play(self) -> None:
        if self.human or self.match is None or self.match.done:
            return
        if self.playing:
            self._stop_playing()
            return
        self.playing = True
        self._update_button_states()
        self._schedule_next()

    def _turn_delay_ms(self) -> int:
        try:
            return int(max(30.0, float(self.speed_var.get())))
        except (TypeError, ValueError):
            return 250

    def _schedule_next(self) -> None:
        self._cancel_after()
        if not self.playing or self.match is None or self.match.done:
            return
        self._after_id = self.root.after(self._turn_delay_ms(), self._play_tick)

    def _play_tick(self) -> None:
        self._after_id = None
        if not self.playing or self.match is None or self.match.done:
            self._stop_playing()
            return
        self._push_undo()
        self._refresh_all(self.match.step())
        if self.match.done:
            self._stop_playing()
        else:
            self._schedule_next()

    # -- mouse selection (Human mode) ----------------------------------------
    def _on_board_click(self, event: Any) -> None:
        if self.match is None or self.match.done or not self.human:
            return
        cell = cell_at_canvas(
            event.x,
            event.y,
            self._board_n,
            self._board_size,
            int(round(self._board_margin)),
        )
        if cell is None:
            return
        k = self.match.config.k
        if cell in self.selected_cells:
            self.selected_cells.remove(cell)
        elif len(self.selected_cells) < k:
            self.selected_cells.append(cell)
        else:
            self.info_var.set(
                f"Already selected {k} cells; click a selected cell to deselect it."
            )
            return
        self._draw_board()
        self._update_status()
        self._update_button_states()

    # -- refresh -------------------------------------------------------------
    def _refresh_all(self, outcome: TurnOutcome | None = None) -> None:
        # A rapid second step starts where the previous frame left off.
        previous = self._moving_ship
        self._cancel_ship_motion()
        if (
            outcome is not None
            and self.show_ship_var.get()
            and outcome.state_before != outcome.state_after
        ):
            self._moving_ship = previous or ship_pose(outcome.state_before, self._board_n)
        self._draw_board()
        self._draw_heatmap()
        self._update_status()
        self._draw_entropy_chart()
        if outcome is None:
            self._draw_performance()
        self._draw_outcomes()
        self._update_recent_log()
        self._update_sparklines()
        self._update_button_states()
        if self._moving_ship is not None and outcome is not None:
            end = ship_pose(outcome.state_after, self._board_n)
            self._animate_ship(self._moving_ship, end)

    def _cancel_ship_motion(self) -> None:
        if self._ship_frame_id is not None:
            self.root.after_cancel(self._ship_frame_id)
            self._ship_frame_id = None
        self._moving_ship = None

    def _animate_ship(self, start: ShipPose, end: ShipPose) -> None:
        # Leave time for the ship to settle before the next automatic salvo.
        duration = min(360, self._turn_delay_ms() * 0.88) if self.playing else 360
        started = time.perf_counter()

        def frame() -> None:
            self._ship_frame_id = None
            elapsed = (time.perf_counter() - started) * 1000
            pose = interpolate_ship(start, end, elapsed / duration)
            self._moving_ship = pose if elapsed < duration else None
            if elapsed < duration:
                delay = min(SHIP_FRAME_MS, math.ceil(duration - elapsed))
                self._ship_frame_id = self.root.after(delay, frame)
            self._draw_ship_overlay(pose)

        self._ship_frame_id = self.root.after(SHIP_FRAME_MS, frame)

    def _update_button_states(self) -> None:
        match = self.match
        done = match is None or match.done
        if self.human or done:
            self._set_button_enabled(self.play_btn, False)
            self.play_btn.configure(text="Play")
        else:
            self._set_button_enabled(self.play_btn, True)
            self.play_btn.configure(text="Pause" if self.playing else "Play")
        self._set_button_enabled(self.step_btn, not (done or self.human))
        can_fire = (
            self.human
            and not done
            and match is not None
            and len(self.selected_cells) == match.config.k
        )
        self._set_button_enabled(self.fire_btn, can_fire)
        if hasattr(self, "undo_btn"):
            self._set_button_enabled(self.undo_btn, bool(self._undo_stack))

    # -- drawing: board ------------------------------------------------------
    def _draw_board_labels(self, n: int, margin: float, cell: float) -> None:
        x_canvas = self.board_x_labels
        y_canvas = self.board_y_labels
        x_canvas.delete("all")
        y_canvas.delete("all")
        for i in range(n):
            pos = margin + (i + 0.5) * cell
            x_canvas.create_text(
                pos,
                5,
                text=grid_label(i),
                font=(FONT_FAMILY, 7),
                fill=MUTED_COLOR,
            )
            y_canvas.create_text(
                7,
                pos,
                text=str(i + 1),
                font=(FONT_FAMILY, 7),
                fill=MUTED_COLOR,
            )

    def _draw_board(self) -> None:
        canvas = self.board_canvas
        canvas.delete("all")
        match = self.match
        if match is None:
            return
        cfg = match.config
        n = cfg.n
        self._board_n = n
        margin, cell = board_grid_geometry(n, self._board_size, BOARD_MARGIN)
        self._board_margin = margin
        self._board_cell = cell
        self._draw_board_labels(n, margin, cell)

        # Base cells.
        for row in range(n):
            for col in range(n):
                x0 = margin + col * cell
                y0 = margin + row * cell
                canvas.create_rectangle(
                    x0,
                    y0,
                    x0 + cell,
                    y0 + cell,
                    fill=UNKNOWN_CELL,
                    outline=GRID_COLOR,
                    width=1,
                )
        # Crisp grid lines over the cell seams.
        grid_end = margin + n * cell
        for i in range(n + 1):
            pos = margin + i * cell
            canvas.create_line(
                margin, pos, grid_end, pos, fill=GRID_COLOR, width=1
            )
            canvas.create_line(
                pos, margin, pos, grid_end, fill=GRID_COLOR, width=1
            )

        # Shots from history; older salvos fade.  Hits fill the cell red with
        # a bright ring on the newest salvo; misses are centered grey dots.
        history = match.history if self.show_history_var.get() else match.history[-1:]
        last_index = len(history) - 1
        for index, outcome in enumerate(history):
            age = last_index - index
            for cell_idx, hit in zip(outcome.salvo, outcome.hits):
                c = int(cell_idx)
                row, col = divmod(c, n)
                x0 = margin + col * cell
                y0 = margin + row * cell
                cx = x0 + cell / 2.0
                cy = y0 + cell / 2.0
                if hit:
                    canvas.create_rectangle(
                        x0 + 1,
                        y0 + 1,
                        x0 + cell - 1,
                        y0 + cell - 1,
                        fill=salvo_cell_color(True, age),
                        outline="",
                    )
                    if age == 0:
                        r = max(2.0, cell * 0.21)
                        canvas.create_oval(
                            cx - r,
                            cy - r,
                            cx + r,
                            cy + r,
                            outline="#ffffff",
                            width=2,
                        )
                else:
                    r = max(1.5, cell * 0.15)
                    canvas.create_oval(
                        cx - r,
                        cy - r,
                        cx + r,
                        cy + r,
                        fill=salvo_cell_color(False, age),
                        outline="",
                    )

        last_outcome: TurnOutcome | None = history[-1] if history else None

        # Reveal highlight (pre-move state reported by the last turn).
        if last_outcome is not None and last_outcome.reveal is not None:
            reveal_state = last_outcome.reveal
            if 0 <= reveal_state < match.tables.num_states and bool(
                match.tables.valid_state[reveal_state]
            ):
                head = int(match.tables.head_cell[reveal_state])
                tail = int(match.tables.tail_cell[reveal_state])
                for c in (head, tail):
                    row, col = divmod(c, n)
                    x0 = margin + col * cell
                    y0 = margin + row * cell
                    canvas.create_rectangle(
                        x0 + 2,
                        y0 + 2,
                        x0 + cell - 2,
                        y0 + cell - 2,
                        outline=REVEAL_COLOR,
                        width=3,
                    )

        if self.show_ship_var.get():
            self._draw_ship_overlay(self._moving_ship or ship_pose(match.game.state, n))
        else:
            self._cancel_ship_motion()

        # Human selection outlines.
        if self.human:
            for c in self.selected_cells:
                row, col = divmod(c, n)
                x0 = margin + col * cell
                y0 = margin + row * cell
                canvas.create_rectangle(
                    x0 + 3,
                    y0 + 3,
                    x0 + cell - 3,
                    y0 + cell - 3,
                    outline=SELECT_COLOR,
                    width=3,
                )

    def _draw_ship_overlay(self, pose: ShipPose) -> None:
        """Move just the ship, leaving the grid, shots and selection intact."""
        canvas = self.board_canvas
        x, y, angle = pose
        cell = self._board_cell
        hx = self._board_margin + x * cell
        hy = self._board_margin + y * cell
        radians = math.radians(angle)
        tx = hx - math.sin(radians) * cell
        ty = hy + math.cos(radians) * cell
        length = max(24, round(1.96 * cell))
        key = (length, angle)
        changed = key != self._ship_photo_key
        if changed:
            self._ship_photo = load_rotated_ship_photo(self.root, length, -angle)
            self._ship_photo_key = key
        if self._ship_photo is not None:
            cx, cy = (hx + tx) / 2, (hy + ty) / 2
            if not canvas.find_withtag("ship"):
                canvas.create_image(cx, cy, image=self._ship_photo, tags="ship")
            else:
                canvas.coords("ship", cx, cy)
                if changed:
                    canvas.itemconfigure("ship", image=self._ship_photo)
            return

        # Without Pillow keep the two cell outlines and heading marker.
        if canvas.find_withtag("ship"):
            canvas.coords("ship", tx, ty, hx, hy)
        else:
            canvas.create_line(
                tx, ty, hx, hy, arrow=tk.LAST, width=3, fill=SHIP_COLOR,
                arrowshape=(10, 14, 5), tags="ship",
            )
            for tag in ("bow", "stern"):
                canvas.create_rectangle(0, 0, 0, 0, outline=SHIP_COLOR, width=3, tags=tag)
            canvas.create_text(
                0, 0, font=(FONT_FAMILY, 8, "bold"), fill=SHIP_COLOR, tags="heading"
            )
        r = cell / 2 - 2
        for tag, cx, cy in (("bow", hx, hy), ("stern", tx, ty)):
            canvas.coords(tag, cx - r, cy - r, cx + r, cy + r)
        canvas.coords("heading", hx, hy - cell * 0.32)
        heading = "NESW"[round(angle / 90) % 4]
        canvas.itemconfigure("heading", text=f"head {heading}")

    # -- drawing: heatmap ----------------------------------------------------
    def _draw_heat_axes(self, n: int, margin: float, cell: float) -> None:
        self.heat_x_labels.delete("all")
        self.heat_y_labels.delete("all")
        for i in range(n):
            pos = margin + (i + 0.5) * cell
            self.heat_x_labels.create_text(
                pos,
                5,
                text=grid_label(i),
                font=(FONT_FAMILY, 6),
                fill=MUTED_COLOR,
            )
            self.heat_y_labels.create_text(
                6,
                pos,
                text=str(i + 1),
                font=(FONT_FAMILY, 6),
                fill=MUTED_COLOR,
            )

    def _draw_heat_gradient(self) -> None:
        canvas = getattr(self, "heat_gradient_canvas", None)
        if canvas is None:
            return
        canvas.delete("all")
        width = max(int(canvas.winfo_width()), 120)
        if width <= 1:
            width = 150
        height = 8
        steps = 40
        for i in range(steps):
            x0 = width * i / steps
            x1 = width * (i + 1) / steps + 1
            canvas.create_rectangle(
                x0,
                0,
                x1,
                height,
                fill=heat_color(i / (steps - 1), 1.0),
                outline="",
            )

    def _draw_heatmap(self) -> None:
        canvas = self.heat_canvas
        canvas.delete("all")
        match = self.match
        if match is None:
            return
        n = match.config.n
        margin, cell = board_grid_geometry(n, HEAT_SIZE, HEAT_MARGIN)
        self._draw_heat_axes(n, margin, cell)

        show = bool(self.show_belief_var.get())
        agent = match.agent
        has_belief = show and agent is not None and agent.uses_belief
        marginals = agent.marginals if has_belief and agent is not None else None
        valid_states = int(match.tables.num_valid_states)
        uniform = math.log2(max(valid_states, 2))
        vmax = 0.0
        if has_belief and marginals is not None and marginals.size:
            vmax = float(marginals.max())

        if not show:
            self.heat_info_var.set("heatmap hidden")
            self.heat_max_var.set("—")
            self.legend_scale_hi_var.set("max")
            self.legend_note_var.set(
                "Heatmap hidden. Tick Heatmap to show the marginal "
                "probability that each cell holds the ship."
            )
        elif agent is None:
            self.heat_info_var.set("human mode - no belief")
            self.heat_max_var.set("—")
            self.legend_scale_hi_var.set("max")
            self.legend_note_var.set(
                "Human mode: no belief state. Click cells on the board to "
                "select salvos."
            )
        elif not agent.uses_belief:
            self.heat_info_var.set(f"{match.agent_label}: no belief")
            self.heat_max_var.set("—")
            self.legend_scale_hi_var.set("max")
            self.legend_note_var.set(
                f"{match.agent_label} does not track a belief distribution."
            )
        elif marginals is not None:
            entropy = agent.belief_entropy
            self.heat_info_var.set(
                f"max p={vmax:.3f}, H={entropy:.2f} bits"
            )
            self.heat_max_var.set(f"{vmax:.3f}" if vmax > 0 else "—")
            self.legend_scale_hi_var.set(f"{vmax:.2f}" if vmax > 0 else "max")
            entropies = match.entropy_history
            if entropies:
                current_entropy = (
                    float(entropy) if entropy is not None else entropies[-1]
                )
                self.legend_note_var.set(
                    f"{match.agent_label} concentrates mass where the ship "
                    f"can be. Entropy moved from {uniform:.2f} to "
                    f"{current_entropy:.2f} bits."
                )
            else:
                self.legend_note_var.set(
                    f"{match.agent_label} spreads probability over "
                    f"{valid_states} hidden states. Uniform prior "
                    f"{uniform:.2f} bits."
                )
        else:  # pragma: no cover - defensive
            self.heat_info_var.set("")

        for row in range(n):
            for col in range(n):
                x0 = margin + col * cell
                y0 = margin + row * cell
                if has_belief and marginals is not None:
                    fill = heat_color(float(marginals[row * n + col]), vmax)
                else:
                    fill = "#e2e8f0"
                canvas.create_rectangle(
                    x0,
                    y0,
                    x0 + cell,
                    y0 + cell,
                    fill=fill,
                    outline=CARD_BORDER,
                    width=1,
                )

        if not show:
            canvas.create_text(
                HEAT_SIZE / 2,
                HEAT_SIZE / 2,
                text="Belief heatmap hidden",
                font=(FONT_FAMILY, 10),
                fill=MUTED_COLOR,
            )
        elif agent is None:
            canvas.create_text(
                HEAT_SIZE / 2,
                HEAT_SIZE / 2,
                text="Human mode\n(no belief filter)",
                font=(FONT_FAMILY, 9),
                fill=MUTED_COLOR,
                justify="center",
            )
        elif not agent.uses_belief:
            canvas.create_text(
                HEAT_SIZE / 2,
                HEAT_SIZE / 2,
                text=f"{match.agent_label}\n(no belief over states)",
                font=(FONT_FAMILY, 9),
                fill=MUTED_COLOR,
                justify="center",
            )

    # -- drawing: mission ship visual ---------------------------------------
    def _draw_ship_visual(self) -> None:
        canvas = getattr(self, "ship_visual_canvas", None)
        if canvas is None:
            return
        canvas.delete("all")
        width = max(int(canvas.winfo_width()), 220)
        if width <= 1:
            width = 260
        height = max(60, canvas.winfo_height())
        cx = width / 2.0
        cy = height / 2.0
        radius = height / 2 - 6
        canvas.create_oval(
            cx - radius,
            cy - radius,
            cx + radius,
            cy + radius,
            outline=CARD_BORDER,
            dash=(3, 3),
        )
        target_height = int(radius * 2)
        if (
            self._ship_visual_photo is None
            or self._ship_visual_height != target_height
        ):
            self._ship_visual_photo = load_ship_photo(
                self.root, height=target_height, variant="light"
            )
            self._ship_visual_height = target_height
        if self._ship_visual_photo is not None:
            canvas.create_image(
                cx, cy, image=self._ship_visual_photo, anchor="center"
            )
        canvas.create_text(
            10,
            height - 7,
            text=self.ship_caption_var.get(),
            anchor="sw",
            font=(FONT_FAMILY, 6),
            fill=MUTED_DARK,
        )

    # -- status / dashboard values ------------------------------------------
    @staticmethod
    def _tone_colors(tone: str) -> tuple[str, str, str]:
        if tone == "blue":
            return BLUE_SOFT, BLUE_COLOR, BLUE_COLOR
        if tone == "orange":
            return ORANGE_SOFT, ORANGE_COLOR, ORANGE_COLOR
        if tone == "muted":
            return CARD_BG_ALT, CARD_BORDER, MUTED_COLOR
        return ACCENT_SOFT, ACCENT_COLOR, ACCENT_COLOR

    @staticmethod
    def _apply_pill_tone(
        pill: Any, dot: Any, text: Any, tone: str
    ) -> None:
        bg, border, fg = BattleshipApp._tone_colors(tone)
        pill.configure(bg=bg, highlightbackground=border)
        dot.configure(bg=bg, fg=fg)
        text.configure(bg=bg, fg=fg)

    def _style_tag(self, key: str, bg: str, fg: str) -> None:
        label = self._tag_labels.get(key)
        if label is not None:
            label.configure(bg=bg, fg=fg)

    def _update_status(self) -> None:
        match = self.match
        if match is None:
            return
        g = match.game
        cfg = match.config
        self.turn_var.set(f"{g.turn} / {cfg.max_turns}")
        self.shells_var.set(str(g.shells))
        self.hp_status_var.set(f"{g.hp} / {cfg.ship_hp}")
        self.time_var.set(format_decision_time(match.last_decision_time))

        agent = match.agent
        if agent is not None and agent.uses_belief and agent.belief_entropy is not None:
            entropy_text = f"{agent.belief_entropy:.2f} bits"
        elif self.human:
            entropy_text = "n/a (human)"
        else:
            entropy_text = "n/a (no belief)"
        self.entropy_var.set(entropy_text)
        self.outcome_var.set(match.result_summary())

        if match.done:
            self.header_status_var.set("Victory" if match.sunk else "Turn limit")
            pill_tone = "green" if match.sunk else "orange"
        elif self.human:
            self.header_status_var.set(f"Manual · Mode {cfg.mode}")
            pill_tone = "blue"
        else:
            self.header_status_var.set(f"Tracking · Mode {cfg.mode}")
            pill_tone = "green"
        if hasattr(self, "status_pill_frame"):
            self._apply_pill_tone(
                self.status_pill_frame,
                self.status_dot_lbl,
                self.status_text_lbl,
                pill_tone,
            )

        # Top subtitle and mission panel.
        label = match.agent_label
        self.subtitle_var.set(self._subtitle_text())
        base_agent, _, assumed = label.partition("@")
        self.mission_agent_var.set("Human" if self.human else base_agent)
        if self.human:
            desc = "manual control"
        elif base_agent == "HMM":
            if assumed and assumed != cfg.enemy:
                desc = f"assuming {assumed}"
            else:
                desc = "matched model"
        else:
            desc = AGENT_DESCRIPTIONS.get(base_agent, "")
            if base_agent in AGENT_METHODS:
                desc = f"{desc} · {cfg.effective_method}"
        self.mission_desc_var.set(desc)
        self.mission_agent_help_var.set(
            AGENT_HELP["Human"] if self.human else AGENT_HELP.get(base_agent, "")
        )

        if match.done:
            mission_status = "Sunk" if match.sunk else "Escaped"
            mission_tone = "green" if match.sunk else "orange"
        elif self.human:
            mission_status = "Manual"
            mission_tone = "blue"
        elif agent is not None and agent.uses_belief:
            mission_status = "Locked on"
            mission_tone = "green"
        else:
            mission_status = "Sweeping"
            mission_tone = "blue"
        self.mission_status_var.set(mission_status)
        if hasattr(self, "mission_status_pill"):
            self._apply_pill_tone(
                self.mission_status_pill,
                self.mission_status_dot,
                self.mission_status_lbl,
                mission_tone,
            )

        self.enemy_metric_var.set(
            f"{cfg.enemy} · {ENEMY_SHORT.get(cfg.enemy, '')}".strip(" ·")
        )
        self.reveal_metric_var.set(format_probability_short(cfg.reveal_p))
        self.decision_metric_var.set(format_decision_time(match.last_decision_time))
        valid_states = int(match.tables.num_valid_states)
        self.states_metric_var.set(f"{valid_states} valid")
        self.foot_hp_var.set(f"{g.hp} / {cfg.ship_hp}")
        self.foot_turn_var.set(str(g.turn))
        if match.history:
            last = match.history[-1]
            salvo_text = "[" + ", ".join(str(c) for c in last.salvo) + "]"
            suffix = "hit" if last.damage == 1 else "hits"
            self.foot_salvo_var.set(f"{salvo_text} · {last.damage} {suffix}")
        else:
            self.foot_salvo_var.set("—")

        # Board card subtitle and fixed Mode-A badge.
        if hasattr(self, "engagement_sub_lbl"):
            self.engagement_sub_lbl.configure(
                text=(
                    "Shots and reveal contacts on the "
                    f"{cfg.n} × {cfg.n} board"
                )
            )
        for _mode_key, mode_lbl in self._mode_seg_labels.items():
            mode_lbl.configure(bg=ACCENT_SOFT, fg=ACCENT_COLOR)

        # KPI tags/subtitles.
        turn = g.turn
        max_turns = max(1, cfg.max_turns)
        pct = int(round(100.0 * turn / max_turns))
        self.turn_tag_var.set(f"{pct}% elapsed")
        self.turn_sub_var.set(
            "awaiting first salvo"
            if turn == 0
            else f"{max(0, cfg.max_turns - turn)} turns remaining"
        )

        if turn > 0:
            self.shells_tag_var.set(f"{g.shells / turn:.1f} / turn")
        else:
            self.shells_tag_var.set(f"k = {cfg.k}")
        perf_rows = load_agent_performance().get((cfg.enemy, cfg.mode), [])
        baseline = next(
            (
                float(r["shells"])
                for r in perf_rows
                if str(r["label"]) == base_agent
            ),
            None,
        )
        if baseline is not None:
            self.shells_sub_var.set(f"vs {baseline:.0f} exp. avg")
        else:
            self.shells_sub_var.set("cost so far")

        if g.hp <= 0:
            hp_tag, hp_sub = "sunk", "ship sunk"
            self._style_tag("hp", ORANGE_SOFT, ORANGE_COLOR)
        elif g.hp == 1 and cfg.ship_hp > 1:
            hp_tag, hp_sub = "critical", "one hit from sinking"
            self._style_tag("hp", ORANGE_SOFT, ORANGE_COLOR)
        elif g.hp < cfg.ship_hp:
            hp_tag = "damaged"
            hp_sub = f"{cfg.ship_hp - g.hp} hit(s) taken · {g.hp} left"
            self._style_tag("hp", ORANGE_SOFT, ORANGE_COLOR)
        else:
            hp_tag, hp_sub = "full", "hull intact"
            self._style_tag("hp", ACCENT_SOFT, ACCENT_COLOR)
        self.hp_tag_var.set(hp_tag)
        self.hp_sub_var.set(hp_sub)

        uniform = math.log2(max(valid_states, 2))
        if agent is not None and agent.uses_belief:
            entropies = match.entropy_history
            if len(entropies) >= 2:
                delta = entropies[-1] - entropies[-2]
                if delta < -1e-9:
                    ent_tag = f"↓ {abs(delta):.2f}"
                elif delta > 1e-9:
                    ent_tag = f"↑ {delta:.2f}"
                else:
                    ent_tag = "→ 0.00"
            elif entropies:
                ent_tag = "prior"
            else:
                ent_tag = "—"
            self.entropy_tag_var.set(ent_tag)
            self.entropy_sub_var.set(f"uniform prior {uniform:.2f} bits")
        elif self.human:
            self.entropy_tag_var.set("n/a")
            self.entropy_sub_var.set("human control")
        else:
            self.entropy_tag_var.set("n/a")
            self.entropy_sub_var.set("agent has no belief")
        self._style_tag("turn", ACCENT_SOFT, ACCENT_COLOR)
        self._style_tag("shells", ACCENT_SOFT, ACCENT_COLOR)
        self._style_tag("entropy", ACCENT_SOFT, ACCENT_COLOR)

        # Ship visual caption follows the reveal toggle.
        self.ship_caption_var.set(
            "EVADING SHIP · REVEALED"
            if bool(self.show_ship_var.get())
            else "EVADING SHIP · HIDDEN"
        )
        self._draw_ship_visual()

        # Board footer / message line.
        if match.history:
            o = match.history[-1]
            parts = [
                f"Turn {o.turn}: salvo [{','.join(str(c) for c in o.salvo)}] -> "
                f"{o.damage} hit(s), HP {o.hp_after}/{cfg.ship_hp}"
            ]
            if o.reveal is not None:
                head, tail = match.game.render_cells(o.reveal)
                parts.append(f"REVEAL pre-move head={head}, tail={tail}")
            if o.action is not None:
                parts.append(f"enemy {ACTION_NAMES[o.action]}")
            if self.human:
                parts.append(
                    f"selected {len(self.selected_cells)}/{cfg.k}: "
                    f"{sorted(self.selected_cells)}"
                )
            self.info_var.set(" | ".join(parts))
        elif self.human:
            self.info_var.set(
                f"Human mode: click {cfg.k} cells on the board, then press Fire "
                f"(selected 0/{cfg.k})."
            )
        else:
            self.info_var.set(
                f"{match.agent_label} vs {cfg.enemy} | Mode {cfg.mode} | "
                "press Step or Play. Tick 'Reveal ship' to show the hidden ship."
            )

    # -- drawing: KPI sparklines --------------------------------------------
    def _update_sparklines(self) -> None:
        match = self.match
        if match is None:
            return
        cfg = match.config
        history = match.history
        cumulative_shells: list[float] = []
        total = 0.0
        for _outcome in history:
            total += cfg.k
            cumulative_shells.append(total)
        hp_series = [float(cfg.ship_hp)] + [float(o.hp_after) for o in history]
        turn_series = [
            (index + 1) / max(1, cfg.max_turns) for index in range(len(history))
        ]
        entropy_series: list[float] = []
        if match.agent is not None and match.agent.uses_belief:
            entropy_series = list(match.entropy_history)
        self._spark_series = {
            "turn": turn_series,
            "shells": cumulative_shells,
            "hp": hp_series,
            "entropy": entropy_series,
        }
        for key in self._spark_canvases:
            self._draw_sparkline(key)

    def _draw_sparkline(self, key: str) -> None:
        canvas = self._spark_canvases.get(key)
        if canvas is None:
            return
        canvas.delete("all")
        width = int(canvas.winfo_width())
        height = int(canvas.winfo_height())
        if width <= 1:
            width = 84
        if height <= 1:
            height = 28
        colors = {
            "turn": ACCENT_COLOR,
            "shells": BLUE_COLOR,
            "hp": ORANGE_COLOR,
            "entropy": PURPLE_COLOR,
        }
        color = colors.get(key, ACCENT_COLOR)
        series = getattr(self, "_spark_series", {}).get(key, [])
        if not series:
            canvas.create_line(
                2, height / 2, width - 2, height / 2, fill=CARD_BORDER, width=2
            )
            return
        if len(series) == 1:
            yy = height / 2.0
            canvas.create_line(2, yy, width - 2, yy, fill=color, width=2)
            canvas.create_oval(
                width - 6, yy - 2.5, width - 1, yy + 2.5,
                fill=color, outline=color,
            )
            return
        low = min(series)
        high = max(series)
        if high - low < 1e-9:
            ys = [height / 2.0 for _ in series]
        else:
            ys = [
                (height - 5.0)
                - (value - low) / (high - low) * (height - 8.0)
                for value in series
            ]
        xs = [
            3.0 + (width - 6.0) * index / (len(series) - 1)
            for index in range(len(series))
        ]
        coords: list[float] = []
        for x, y in zip(xs, ys):
            coords.extend((x, y))
        canvas.create_line(*coords, fill=color, width=2)
        canvas.create_oval(
            xs[-1] - 2.5,
            ys[-1] - 2.5,
            xs[-1] + 2.5,
            ys[-1] + 2.5,
            fill=color,
            outline=color,
        )

    # -- drawing: entropy area chart ----------------------------------------
    def _draw_entropy_chart(self) -> None:
        canvas = self._entropy_canvas
        if canvas is None:
            return
        canvas.delete("all")
        match = self.match
        if match is None:
            return
        width = int(canvas.winfo_width())
        if width <= 1:
            width = 320
        height = int(canvas.winfo_height())
        if height <= 1:
            height = 76

        for row in range(1, 4):
            y = height * row / 4.0
            canvas.create_line(
                0, y, width, y, fill=BORDER_SOFT, width=1
            )

        agent = match.agent
        if agent is None or not agent.uses_belief:
            self.entropy_mini_var.set("n/a")
            message = (
                "Human mode · no belief entropy"
                if self.human
                else "Agent has no belief entropy"
            )
            canvas.create_text(
                width / 2.0,
                height / 2.0,
                text=message,
                font=(FONT_FAMILY, 8),
                fill=MUTED_COLOR,
            )
            return

        valid_states = int(match.tables.num_valid_states)
        uniform = math.log2(max(valid_states, 2))
        entropies = match.entropy_history
        if not entropies:
            self.entropy_mini_var.set(f"{uniform:.2f} bits prior")
            canvas.create_text(
                width / 2.0,
                height / 2.0,
                text=f"No decisions yet · uniform prior {uniform:.2f} bits",
                font=(FONT_FAMILY, 8),
                fill=MUTED_COLOR,
            )
            return

        current_entropy = (
            float(agent.belief_entropy)
            if agent.belief_entropy is not None
            else entropies[-1]
        )
        self.entropy_mini_var.set(f"{current_entropy:.2f} bits")
        top = max(uniform, max(entropies)) * 1.10
        if top <= 0.0:
            top = 1.0
        pad_top = 5.0
        pad_bottom = 5.0
        plot_h = height - pad_top - pad_bottom

        def y_for(value: float) -> float:
            ratio = max(0.0, min(1.0, value / top))
            return height - pad_bottom - ratio * plot_h

        # Uniform-prior reference line.
        prior_y = y_for(uniform)
        canvas.create_line(
            0, prior_y, width, prior_y, fill=MUTED_COLOR, width=1, dash=(3, 3)
        )

        count = len(entropies)
        if count == 1:
            xs = [width - 5.0]
        else:
            xs = [
                2.0 + (width - 7.0) * index / (count - 1)
                for index in range(count)
            ]
        ys = [y_for(value) for value in entropies]
        if count >= 2:
            fill_coords: list[float] = [xs[0], height - pad_bottom]
            for x, y in zip(xs, ys):
                fill_coords.extend((x, y))
            fill_coords.extend((xs[-1], height - pad_bottom))
            canvas.create_polygon(
                fill_coords, fill="#bbf7d0", outline=""
            )
        line_coords: list[float] = []
        for x, y in zip(xs, ys):
            line_coords.extend((x, y))
        if count >= 2:
            canvas.create_line(
                *line_coords, fill=ACCENT_COLOR, width=2, joinstyle="round"
            )
        canvas.create_oval(
            xs[-1] - 3.2,
            ys[-1] - 3.2,
            xs[-1] + 3.2,
            ys[-1] + 3.2,
            fill=ACCENT_COLOR,
            outline=ACCENT_COLOR,
        )

    # -- drawing: agent performance bars ------------------------------------
    def _draw_performance(self) -> None:
        canvas = self._perf_canvas
        if canvas is None:
            return
        canvas.delete("all")
        match = self.match
        if match is None:
            return
        cfg = match.config
        rows = load_agent_performance().get((cfg.enemy, cfg.mode), [])
        metric = self._perf_metric
        width = int(canvas.winfo_width())
        height = int(canvas.winfo_height())
        if width <= 1:
            width = 360
        if height <= 1:
            height = 112

        for key, label in self._perf_seg_labels.items():
            active = key == metric
            label.configure(
                bg=ACCENT_SOFT if active else CARD_HEAD_BG,
                fg=ACCENT_COLOR if active else MUTED_COLOR,
            )

        if not rows:
            self.perf_sub_var.set(
                "Mean shells to sink · experiment data unavailable"
            )
            if hasattr(self, "perf_sub_lbl") and self.perf_sub_lbl is not None:
                self.perf_sub_lbl.configure(
                    text="Mean shells to sink · exp1 data unavailable"
                )
            canvas.create_text(
                width / 2.0,
                height / 2.0,
                text="No experiment data in results/exp1_main.csv",
                font=(FONT_FAMILY, 8),
                fill=MUTED_COLOR,
            )
            return

        games = int(rows[0].get("games", 0))
        games_txt = f"{games:,} games" if games else "exp1"
        metric_title = "Mean shells to sink" if metric == "shells" else "Mean turns to sink"
        subtitle = f"{metric_title} · {cfg.enemy} · Mode {cfg.mode} · {games_txt}"
        self.perf_sub_var.set(subtitle)
        if hasattr(self, "perf_sub_lbl") and self.perf_sub_lbl is not None:
            self.perf_sub_lbl.configure(text=subtitle)

        values = [float(row[metric]) for row in rows]
        max_value = max(values) if values else 1.0
        if max_value <= 0:
            max_value = 1.0
        best_index = values.index(min(values))
        row_h = height / max(len(rows), 1)
        track_x = 64.0
        value_w = 44.0
        track_w = max(30.0, width - track_x - value_w - 4.0)
        for index, row in enumerate(rows):
            cy = row_h * (index + 0.5)
            is_best = index == best_index
            name_color = ACCENT_COLOR if is_best else TEXT_SOFT
            canvas.create_text(
                3,
                cy,
                text=str(row["label"]),
                anchor="w",
                font=(FONT_FAMILY, 8, "bold" if is_best else "normal"),
                fill=name_color,
            )
            y0 = cy - 3.6
            y1 = cy + 3.6
            canvas.create_polygon(
                rounded_points(track_x, y0, track_x + track_w, y1, 3.6),
                smooth=True,
                splinesteps=8,
                fill="#e2e8f0",
                outline="",
            )
            fraction = max(0.0, min(1.0, values[index] / max_value))
            fill_w = max(4.0, track_w * fraction)
            fill_color = ACCENT_COLOR if is_best else BLUE_COLOR
            canvas.create_polygon(
                rounded_points(track_x, y0, track_x + fill_w, y1, 3.6),
                smooth=True,
                splinesteps=8,
                fill=fill_color,
                outline="",
            )
            canvas.create_text(
                width - 3,
                cy,
                text=f"{values[index]:.1f}",
                anchor="e",
                font=(FONT_FAMILY, 8),
                fill=ACCENT_COLOR if is_best else MUTED_COLOR,
            )

    # -- drawing: salvo-outcomes donut --------------------------------------
    def _draw_outcomes(self) -> None:
        match = self.match
        if match is None:
            return
        g = match.game
        cfg = match.config
        history = match.history
        shells = int(g.shells)
        hits = int(sum(int(o.damage) for o in history))
        misses = max(0, shells - hits)
        reveal_count = sum(1 for o in history if o.reveal is not None)
        self.outcome_miss_var.set(str(misses))
        self.outcome_hit_var.set(str(hits))
        self.outcome_reveal_var.set(str(reveal_count))
        self.donut_center_var.set(str(shells))
        self.donut_center_sub_var.set("shells")
        subtitle = f"Current run · {shells} shells"
        self.outcomes_sub_var.set(subtitle)
        if hasattr(self, "outcomes_sub_lbl") and self.outcomes_sub_lbl is not None:
            self.outcomes_sub_lbl.configure(text=subtitle)

        canvas = self.donut_canvas
        if not canvas.find_withtag("total"):
            bbox = (11, 11, 93, 93)
            canvas.create_oval(*bbox, outline=CARD_BORDER, width=11)
            for color in (ACCENT_COLOR, ORANGE_COLOR, PURPLE_COLOR):
                canvas.create_arc(*bbox, style="arc", outline=color, width=11, tags="segment")
            canvas.create_text(52, 47, font=(FONT_FAMILY, 14, "bold"),
                               fill=TEXT_COLOR, tags="total")
            canvas.create_text(52, 62, text="shells", font=(FONT_FAMILY, 7), fill=MUTED_DARK)

        counts = (misses, hits, reveal_count)
        total = max(1, sum(counts))
        start = 90.0
        for arc, count in zip(canvas.find_withtag("segment"), counts):
            # Tk treats a full 360-degree arc as empty.
            extent = -min(359.99, 360.0 * count / total)
            canvas.itemconfigure(arc, start=start, extent=extent,
                                 state="normal" if count else "hidden")
            start += extent
        canvas.itemconfigure("total", text=str(shells))

    # -- drawing: recent-turns observation stream ---------------------------
    def _update_recent_log(self) -> None:
        if not hasattr(self, "log_list"):
            return
        match = self.match
        if match is None:
            return
        cfg = match.config
        history = match.history
        cumulative: list[float] = []
        running = 0.0
        for decision in match.decision_times:
            running += float(decision)
            cumulative.append(running)
        latest_total = cumulative[-1] if cumulative else 0.0

        entries: list[tuple[str, str, str, str]] = []
        for idx in range(len(history) - 1, -1, -1):
            outcome = history[idx]
            if idx == len(history) - 1:
                time_text = "now"
            elif idx < len(cumulative):
                span = max(0.0, latest_total - cumulative[idx])
                if span < 1.0:
                    time_text = f"−{span * 1000.0:.0f} ms"
                else:
                    time_text = f"−{span:.1f} s"
            else:
                time_text = f"T{outcome.turn}"

            hits_txt = (
                f"{outcome.damage} hit" + ("" if outcome.damage == 1 else "s")
                if outcome.damage > 0
                else "all miss"
            )
            dot = RED_COLOR if outcome.damage > 0 else MUTED_COLOR
            entropy_txt = "n/a"
            if (
                match.agent is not None
                and match.agent.uses_belief
                and idx < len(match.entropy_history)
            ):
                entropy_txt = f"{match.entropy_history[idx]:.2f}"
            elif self.human:
                entropy_txt = "n/a (human)"
            salvo_txt = "[" + ", ".join(str(c) for c in outcome.salvo) + "]"
            entries.append(
                (
                    dot,
                    f"Salvo {salvo_txt} · {hits_txt}",
                    f"HP {outcome.hp_after} / {cfg.ship_hp} · entropy {entropy_txt}",
                    time_text,
                )
            )
            if outcome.reveal is not None:
                try:
                    head, tail = match.game.render_cells(outcome.reveal)
                    reveal_title = f"Reveal · head {head}, tail {tail}"
                except Exception:  # pragma: no cover - defensive
                    reveal_title = "Reveal report"
                entries.append(
                    (
                        PURPLE_COLOR,
                        reveal_title,
                        "pre-move position",
                        time_text,
                    )
                )
            if len(entries) >= 4:
                break

        for i, (dot, title, detail, stamp) in enumerate(self._log_rows):
            if i < len(entries):
                color, first, second, when = entries[i]
            else:
                color, first, second, when = CARD_BG, "", "", ""
                if i == 0:
                    first = "No turns yet"
            dot.configure(text="\u25cf", fg=color)
            title.configure(text=first)
            detail.configure(text=second)
            stamp.configure(text=when)

    # -- lifecycle -----------------------------------------------------------
    def _on_close(self) -> None:
        self._stop_playing()
        self._cancel_ship_motion()
        try:
            self.root.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m battleship.gui",
        description="Tkinter GUI for Battleship AI (initial settings can be passed as options).",
    )
    parser.add_argument("--agent", choices=list(AGENTS) + ["Human"], default="HMM")
    parser.add_argument("--agent-method", default="", help="algorithm variant for SEARCH (bfs/dfs/ucs/astar) or GAME (minimax/expectiminimax/alphabeta)")
    parser.add_argument("--assumed-enemy", choices=ENEMIES, default=None)
    parser.add_argument("--enemy", choices=ENEMIES, default="E1")
    parser.add_argument("--mode", choices=("A",), default="A")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--ship-hp", type=int, default=3)
    parser.add_argument("--reveal-p", type=parse_probability, default=DEFAULT_REVEAL_P)
    parser.add_argument("--allow-backward", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not TK_AVAILABLE:
        print(
            "Tkinter is not available in this Python environment "
            f"({TK_IMPORT_ERROR}). Use the console demo instead: "
            "python -m battleship.play",
            file=sys.stderr,
        )
        return 0
    initial_human = args.agent == "Human"
    try:
        initial_config = Config(
            n=args.n,
            k=args.k,
            ship_hp=args.ship_hp,
            mode=args.mode,
            reveal_p=args.reveal_p,
            allow_backward=args.allow_backward,
            agent="HMM" if initial_human else args.agent,
            enemy=args.enemy,
            assumed_enemy=args.assumed_enemy,
            agent_method=args.agent_method,
            seed=args.seed,
        )
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    try:
        root = tk.Tk()
    except Exception as exc:
        print(
            f"No display available ({exc}). Use the console demo instead: "
            "python -m battleship.play --agent HMM --enemy E1 --mode A --seed 3",
            file=sys.stderr,
        )
        return 0
    BattleshipApp(root, initial_config=initial_config, initial_human=initial_human)
    root.mainloop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())




