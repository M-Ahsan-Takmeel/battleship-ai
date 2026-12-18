"""Matplotlib figures built from the CSV files in ``results/``.

The module forces the non-interactive ``Agg`` backend so it can run headless.
Every function takes an output directory, reads whatever CSVs are present and
writes PNG figures back into that directory.  Missing inputs are skipped
silently, so partial runs (for example ``--only exp1``) still produce the
figures whose data exists.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # must be set before pyplot is imported

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import AGENTS, ENEMIES  # noqa: E402

#: Consistent colours for agents / enemies across all figures.
AGENT_COLORS: dict[str, str] = {
    "B1": "#8c8c8c",
    "B2": "#4c72b0",
    "P0": "#dd8452",
    "P1": "#55a868",
    "P2": "#c44e52",
    "P3": "#8172b3",
}
ENEMY_COLORS: dict[str, str] = {"E0": "#55a868", "E1": "#4c72b0", "E2": "#c44e52"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: shells by agent and enemy (Mode A and Mode B)
# ---------------------------------------------------------------------------
def plot_shells_by_agent_enemy(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """Grouped bar chart: mean shells per agent for each enemy and mode."""
    if rows is None:
        rows = _read_csv(out_dir / "exp1_main.csv")
    if not rows:
        return None
    agents = [a for a in AGENTS if any(r["agent"] == a for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
    width = 0.8 / max(len(agents), 1)
    for ax, mode in zip(axes, ("A", "B")):
        x = np.arange(len(ENEMIES))
        for offset, agent in enumerate(agents):
            values = []
            for enemy in ENEMIES:
                match = [
                    r
                    for r in rows
                    if r["experiment"] == "exp1_main"
                    and r["mode"] == mode
                    and r["agent"] == agent
                    and r["enemy"] == enemy
                ]
                values.append(_num(match[0]["mean_shells"]) if match else float("nan"))
            ax.bar(
                x + (offset - (len(agents) - 1) / 2) * width,
                values,
                width=width,
                label=agent,
                color=AGENT_COLORS.get(agent),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"vs {e}" for e in ENEMIES])
        ax.set_ylabel("Mean shells per game (failures = max_turns * k)")
        ax.set_title(f"Mode {mode}: mean shells by agent and enemy")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(ncol=3, fontsize=8)
    fig.suptitle("Experiment 1 - cost to sink the evading ship (lower is better)")
    path = out_dir / "shells_by_agent_enemy.png"
    _save(fig, path)
    return path


# ---------------------------------------------------------------------------
# Figure 2: mismatch matrix heatmaps
# ---------------------------------------------------------------------------
def plot_mismatch_matrix(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """Heatmaps of P2 mean shells for assumed x real enemy (both modes)."""
    if rows is None:
        rows = _read_csv(out_dir / "exp1_mismatch.csv")
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, mode in zip(axes, ("A", "B")):
        grid = np.full((len(ENEMIES), len(ENEMIES)), np.nan)
        for i, assumed in enumerate(ENEMIES):
            for j, enemy in enumerate(ENEMIES):
                for r in rows:
                    if (
                        r["experiment"] == "exp1_mismatch"
                        and r["mode"] == mode
                        and r["assumed_model"] == assumed
                        and r["enemy"] == enemy
                    ):
                        grid[i, j] = _num(r["mean_shells"])
                        break
        image = ax.imshow(grid, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(ENEMIES)))
        ax.set_xticklabels([f"real {e}" for e in ENEMIES])
        ax.set_yticks(range(len(ENEMIES)))
        ax.set_yticklabels([f"assumes {e}" for e in ENEMIES])
        ax.set_title(f"P2 mismatch matrix, Mode {mode}")
        for i in range(len(ENEMIES)):
            for j in range(len(ENEMIES)):
                if not np.isnan(grid[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{grid[i, j]:.1f}",
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if grid[i, j] > np.nanmean(grid) * 0.95
                            else "black"
                        ),
                    )
        fig.colorbar(image, ax=ax, label="Mean shells")
    fig.suptitle("Wrong assumed movement model costs shells (diagonal = matched)")
    path = out_dir / "mismatch_matrix.png"
    _save(fig, path)
    return path


# ---------------------------------------------------------------------------
# Figure 3: sweep curves
# ---------------------------------------------------------------------------
SWEEP_TITLES = {
    "ship_hp": "Ship HP",
    "k": "Salvo size k",
    "reveal_p": "Reveal probability",
    "allow_backward": "Backward move",
    "n": "Board side n",
    "radar_p": "Radar accuracy (Mode B)",
}
SWEEP_XLABELS = {
    "ship_hp": "ship_hp",
    "k": "k (shells per turn)",
    "reveal_p": "reveal_p",
    "allow_backward": "allow_backward",
    "n": "board side n",
    "radar_p": "radar_p",
}


def plot_sweep_curves(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """One panel per Experiment-2 sweep, lines per agent averaged over enemies."""
    if rows is None:
        rows = _read_csv(out_dir / "exp2_sweeps.csv")
    if not rows:
        return None
    sweeps = [s for s in SWEEP_TITLES if any(r["sweep"] == s for r in rows)]
    if not sweeps:
        return None
    cols = 3
    nrows = int(np.ceil(len(sweeps) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(5 * cols, 3.9 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, sweep in zip(axes.flat, sweeps):
        ax.axis("on")
        sweep_rows = [r for r in rows if r["sweep"] == sweep]
        # Keep the original point order as it appears in the CSV.
        point_order: list[str] = []
        for r in sweep_rows:
            if r["sweep_value"] not in point_order:
                point_order.append(r["sweep_value"])
        x_pos = np.arange(len(point_order))
        agents = [a for a in ("B1", "B2", "P0", "P1", "P2", "P3") if any(r["agent"] == a for r in sweep_rows)]
        for agent in agents:
            means: list[float] = []
            for value in point_order:
                vals = [
                    _num(r["mean_shells"])
                    for r in sweep_rows
                    if r["agent"] == agent and r["sweep_value"] == value
                ]
                means.append(float(np.nanmean(vals)) if vals else float("nan"))
            ax.plot(
                x_pos,
                means,
                marker="o",
                label=agent,
                color=AGENT_COLORS.get(agent),
                linewidth=1.8,
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(point_order, rotation=20 if len(point_order) > 5 else 0)
        ax.set_title(SWEEP_TITLES.get(sweep, sweep))
        ax.set_xlabel(SWEEP_XLABELS.get(sweep, sweep))
        ax.set_ylabel("Mean shells (avg over enemies)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    # Fix axis visibility for unused panels.
    for ax in axes.flat[len(sweeps):]:
        ax.axis("off")
    fig.suptitle("Experiment 2 - one-factor sweeps around the default setting")
    path = out_dir / "sweep_curves.png"
    _save(fig, path)
    return path


# ---------------------------------------------------------------------------
# Figure 4: decision time
# ---------------------------------------------------------------------------
def plot_decision_time(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """Decision time per turn and per game for every agent."""
    if rows is None:
        rows = _read_csv(out_dir / "exp1_main.csv")
    if not rows:
        return None
    agents = [a for a in AGENTS if any(r["agent"] == a for r in rows)]
    modes = ("A", "B")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    width = 0.8 / max(len(agents), 1)
    x = np.arange(len(modes))
    for offset, agent in enumerate(agents):
        per_turn = []
        per_game = []
        for mode in modes:
            sel = [
                r
                for r in rows
                if r["experiment"] == "exp1_main"
                and r["agent"] == agent
                and r["mode"] == mode
            ]
            per_turn.append(np.mean([_num(r["time_per_turn_ms"]) for r in sel]) if sel else float("nan"))
            per_game.append(np.mean([_num(r["time_per_game_ms"]) for r in sel]) if sel else float("nan"))
        positions = x + (offset - (len(agents) - 1) / 2) * width
        axes[0].bar(positions, per_turn, width=width, label=agent, color=AGENT_COLORS.get(agent))
        axes[1].bar(positions, per_game, width=width, label=agent, color=AGENT_COLORS.get(agent))
    for ax, title, ylabel in (
        (axes[0], "Decision time per turn", "ms per turn (choose + observe)"),
        (axes[1], "Decision time per game", "ms per game"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels([f"Mode {m}" for m in modes])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=3)
    fig.suptitle("Belief tracking is cheap on a 10x10 board (Python, single core)")
    path = out_dir / "decision_time.png"
    _save(fig, path)
    return path


# ---------------------------------------------------------------------------
# Figure 5: belief entropy over turns
# ---------------------------------------------------------------------------
def plot_belief_entropy(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """Mean belief entropy (bits) per turn for belief agents vs each enemy."""
    if rows is None:
        rows = _read_csv(out_dir / "belief_entropy.csv")
    if not rows:
        return None
    belief_agents = [a for a in ("P0", "P1", "P2", "P3") if any(r["agent"] == a for r in rows)]
    if not belief_agents:
        return None
    modes = sorted({r["mode"] for r in rows})
    fig, axes = plt.subplots(
        len(ENEMIES),
        len(modes),
        figsize=(5.5 * len(modes), 3.4 * len(ENEMIES)),
        squeeze=False,
        sharex=True,
    )
    for row_idx, enemy in enumerate(ENEMIES):
        for col_idx, mode in enumerate(modes):
            ax = axes[row_idx][col_idx]
            for agent in belief_agents:
                sel = [
                    r
                    for r in rows
                    if r["agent"] == agent and r["enemy"] == enemy and r["mode"] == mode
                ]
                if not sel:
                    continue
                turns = [_num(r["turn"]) for r in sel]
                entropy = [_num(r["mean_entropy"]) for r in sel]
                ax.plot(
                    turns,
                    entropy,
                    label=agent,
                    color=AGENT_COLORS.get(agent),
                    linewidth=1.7,
                )
            ax.set_title(f"{enemy} - Mode {mode}")
            ax.set_xlabel("Turn")
            ax.set_ylabel("Mean entropy (bits)")
            ax.grid(alpha=0.3)
            if ax.get_lines():
                ax.legend(fontsize=8)
    fig.suptitle("Mean belief entropy at decision time per turn")
    path = out_dir / "belief_entropy.png"
    _save(fig, path)
    return path


# ---------------------------------------------------------------------------
# Figure 6: spatial cost growth
# ---------------------------------------------------------------------------
def plot_spatial_cost(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """Transition-table memory and P2 decision time as the board grows."""
    if rows is None:
        rows = _read_csv(out_dir / "spatial_cost.csv")
    if not rows:
        return None
    ns = [_num(r["n"]) for r in rows]
    kib = [_num(r["table_memory_bytes"]) / 1024.0 for r in rows]
    ms_turn = [_num(r["time_per_turn_ms"]) for r in rows]
    fig, ax1 = plt.subplots(figsize=(8.2, 4.6))
    ax1.plot(ns, kib, marker="o", color="#4c72b0", label="Table memory (KiB)")
    ax1.set_xlabel("Board side n")
    ax1.set_ylabel("Table memory (KiB)", color="#4c72b0")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(ns, ms_turn, marker="s", color="#c44e52", label="P2 time per turn (ms)")
    ax2.set_ylabel("P2 decision time / turn (ms)", color="#c44e52")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper left")
    ax1.set_title("Spatial cost growth: O(n^2) states and O(n^4) state pairs")
    path = out_dir / "spatial_cost.png"
    _save(fig, path)
    return path


# ---------------------------------------------------------------------------
# Figure 7: failure analysis figures
# ---------------------------------------------------------------------------
def plot_reveal_help(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """Shell reduction from the 1-in-30 reveal per agent and enemy."""
    if rows is None:
        rows = _read_csv(out_dir / "failure_reveal_help.csv")
    if not rows:
        return None
    agents = [a for a in AGENTS if any(r["agent"] == a for r in rows)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / max(len(agents), 1)
    x = np.arange(len(ENEMIES))
    for offset, agent in enumerate(agents):
        vals = []
        for enemy in ENEMIES:
            match = [r for r in rows if r["agent"] == agent and r["enemy"] == enemy]
            vals.append(_num(match[0]["improvement_shells"]) if match else float("nan"))
        ax.bar(
            x + (offset - (len(agents) - 1) / 2) * width,
            vals,
            width=width,
            label=agent,
            color=AGENT_COLORS.get(agent),
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"vs {e}" for e in ENEMIES])
    ax.set_ylabel("Shells saved (reveal_p=1/30 minus reveal_p=0)")
    ax.set_title("Failure analysis: benefit of the rare 1-in-30 reveal (Mode A)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    path = out_dir / "reveal_help.png"
    _save(fig, path)
    return path


def plot_entropy_miss_streaks(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """Belief entropy after increasing numbers of consecutive misses (Mode A)."""
    if rows is None:
        rows = _read_csv(out_dir / "entropy_miss_streaks.csv")
    if not rows:
        return None
    agents = [a for a in ("P0", "P1", "P2", "P3") if any(r.get("agent") == a for r in rows)]
    if not agents:
        agents = [str(rows[0].get("agent", "P2"))]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for agent in agents:
        subset = [r for r in rows if r.get("agent", "P2") == agent]
        streaks = [_num(r["miss_streak"]) for r in subset]
        entropy = [_num(r["mean_entropy"]) for r in subset]
        ax.plot(
            streaks,
            entropy,
            marker="o",
            color=AGENT_COLORS.get(agent),
            label=f"{agent} mean belief entropy",
        )
    first = [r for r in rows if r.get("agent", "P2") == agents[0]]
    ax.plot(
        [_num(r["miss_streak"]) for r in first],
        [_num(r["uniform_entropy"]) for r in first],
        linestyle="--",
        color="#8c8c8c",
        label="Uniform over valid states (log2 of valid count)",
    )
    ax.set_xlabel("Consecutive miss turns")
    ax.set_ylabel("Entropy (bits)")
    ax.set_title(
        "Mode A after repeated misses: P1 drifts to uniform; P2/P3 plateau (~80%)"
    )
    ax.grid(alpha=0.3)
    ax.legend()
    path = out_dir / "entropy_miss_streaks.png"
    _save(fig, path)
    return path


def plot_p3_tolerance(
    out_dir: Path, rows: Sequence[dict[str, Any]] | None = None
) -> Path | None:
    """P3 accuracy as a function of the nearly-equal tolerance (vs E2, Mode A)."""
    if rows is None:
        rows = _read_csv(out_dir / "p3_tolerance_sweep.csv")
    if not rows:
        return None
    agents = [a for a in ("P2", "P3") if any(r["agent"] == a for r in rows)]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    for agent in agents:
        sel = [r for r in rows if r["agent"] == agent]
        xs = [_num(r["p3_tolerance"]) for r in sel]
        ys = [_num(r["mean_shells"]) for r in sel]
        ax.plot(xs, ys, marker="o", label=agent, color=AGENT_COLORS.get(agent))
    ax.set_xlabel("P3 tolerance on cell marginal probability")
    ax.set_ylabel("Mean shells vs E2 (Mode A)")
    ax.set_title("Failure analysis: P3's tolerance trades precision for exploration")
    ax.grid(alpha=0.3)
    ax.legend()
    path = out_dir / "p3_tolerance.png"
    _save(fig, path)
    return path


def make_all_plots(out_dir: str | Path) -> list[Path]:
    """Create every figure whose CSV input exists; return written paths."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    makers = [
        plot_shells_by_agent_enemy,
        plot_mismatch_matrix,
        plot_sweep_curves,
        plot_decision_time,
        plot_belief_entropy,
        plot_spatial_cost,
        plot_reveal_help,
        plot_entropy_miss_streaks,
        plot_p3_tolerance,
    ]
    written: list[Path] = []
    for maker in makers:
        result = maker(directory)
        if result is not None:
            written.append(result)
    return written


__all__ = [name for name in dir() if name.startswith("plot_")] + ["make_all_plots"]
