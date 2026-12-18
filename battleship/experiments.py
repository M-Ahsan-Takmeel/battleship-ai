"""Headless experiment runner (no GUI imports).

Usage
-----
``python -m battleship.experiments --games 1000 --workers 4``

Experiments
-----------
Experiment 1
    B1, B2, P0, P1, P2, P3 against E0, E1, E2 in Mode A and Mode B, plus the
    mismatch matrix P2@E0 / P2@E1 / P2@E2 against every real enemy.
Experiment 2
    One-factor sweeps around the default configuration: ship HP 1..5,
    k = 1/3/5, radar accuracy, reveal probability, backward moves on/off and
    board size 8/10/12.  Also a spatial-cost growth table and a balanced
    setting summary.

Seeding: game ``i`` of every setting uses ``SeedSequence([seed, i])`` with the
base seed from ``--seed``.  All agents therefore face the same initial ship
and the same enemy / radar / reveal randomness for a given game index.

Every settings row is evaluated with the same number of games (``--games``,
default 1000; ``--sweep-games`` can override the number for sweeps, defaulting
to the same value) and a game count can be passed on the command line.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .agents import make_agent  # noqa: F401  (re-exported for convenience/tests)
from .config import (
    AGENTS,
    BELIEF_AGENTS,
    DEFAULT_REVEAL_P,
    ENEMIES,
    Config,
    agent_label,
)
from .match import play_game
from .metrics import summarise_setting
from .transitions import get_tables, table_memory_bytes

DEFAULT_SEED = 12345
SWEEP_AGENTS: tuple[str, ...] = ("B1", "B2", "P2")

#: Column order of the aggregate CSVs.
AGGREGATE_COLUMNS: list[str] = [
    "experiment",
    "sweep",
    "sweep_value",
    "sweep_value_num",
    "agent_label",
    "agent",
    "assumed_model",
    "enemy",
    "mode",
    "n",
    "k",
    "ship_hp",
    "max_turns",
    "reveal_p",
    "radar_p",
    "allow_backward",
    "base_seed",
    "n_games",
    "mean_shells",
    "std_shells",
    "ci95_low",
    "ci95_high",
    "median_shells",
    "mean_turns",
    "std_turns",
    "success_rate",
    "wilson_low",
    "wilson_high",
    "time_per_turn_ms",
    "time_per_game_ms",
    "belief_entries",
    "table_memory_bytes",
]

PER_GAME_COLUMNS: list[str] = [
    "experiment",
    "agent_label",
    "agent",
    "assumed_model",
    "enemy",
    "mode",
    "n",
    "k",
    "ship_hp",
    "reveal_p",
    "radar_p",
    "allow_backward",
    "base_seed",
    "game_index",
    "sunk",
    "turns",
    "shells",
    "decision_time_s",
    "belief_entries",
    "table_memory_bytes",
]


@dataclass(frozen=True)
class Task:
    """One experiment setting (all parameters of one CSV row)."""

    experiment: str  # exp1_main, exp1_mismatch, exp2_sweep, failure_reveal
    sweep: str = ""
    sweep_value: str = ""
    sweep_value_num: float | None = None
    agent: str = "P2"
    assumed_enemy: str | None = None  # override of Config.assumed_enemy
    enemy: str = "E1"
    mode: str = "A"
    n: int = 10
    k: int = 3
    ship_hp: int = 3
    max_turns: int = 60
    reveal_p: float = DEFAULT_REVEAL_P
    radar_p: float = 0.7
    allow_backward: bool = False
    p3_tolerance: float = 0.05
    seed: int = DEFAULT_SEED
    n_games: int = 1000
    record_entropy: bool = False
    record_games: bool = False

    def config(self) -> Config:
        """Build the immutable :class:`Config` for this task."""
        return Config(
            n=self.n,
            k=self.k,
            ship_hp=self.ship_hp,
            max_turns=self.max_turns,
            mode=self.mode,
            reveal_p=self.reveal_p,
            radar_p=self.radar_p,
            allow_backward=self.allow_backward,
            agent=self.agent,
            enemy=self.enemy,
            assumed_enemy=self.assumed_enemy,
            p3_tolerance=self.p3_tolerance,
            seed=self.seed,
        )

    def label(self) -> str:
        """Display label such as ``P2`` or ``P2@E1`` for mismatch rows."""
        if self.agent in ("P2", "P3") and self.assumed_enemy is not None:
            return agent_label(self.agent, self.assumed_enemy, self.enemy)
        return self.agent

    def assumed_model(self, config: Config) -> str:
        """Enemy model actually used by the agent (for the CSV report)."""
        if self.agent == "P0":
            return "none"
        if self.agent == "P1":
            return "E0"
        if self.agent in ("P2", "P3"):
            return config.effective_assumed_enemy
        return ""


# ---------------------------------------------------------------------------
# Worker: run all games of one setting
# ---------------------------------------------------------------------------
def _run_task(task: Task) -> dict[str, Any]:
    """Worker entry point: evaluate one setting and return aggregate data."""
    cfg = task.config()
    tables = get_tables(cfg.n, cfg.allow_backward)
    memory_bytes = table_memory_bytes(tables)
    belief_entries = cfg.num_states if cfg.agent in BELIEF_AGENTS else 0

    shells: list[float] = []
    turns: list[int] = []
    sunk: list[bool] = []
    times: list[float] = []
    per_game: list[dict[str, Any]] | None = [] if task.record_games else None
    entropy_sum = np.zeros(cfg.max_turns, dtype=np.float64) if task.record_entropy else None
    entropy_count = np.zeros(cfg.max_turns, dtype=np.int64) if task.record_entropy else None

    for game_index in range(task.n_games):
        res = play_game(cfg, seed=task.seed, game_index=game_index)
        shells.append(float(res.shells))
        turns.append(int(res.turns))
        sunk.append(bool(res.sunk))
        times.append(float(res.decision_time))
        if per_game is not None:
            per_game.append(
                {
                    "experiment": task.experiment,
                    "agent_label": task.label(),
                    "agent": task.agent,
                    "assumed_model": task.assumed_model(cfg),
                    "enemy": task.enemy,
                    "mode": task.mode,
                    "n": task.n,
                    "k": task.k,
                    "ship_hp": task.ship_hp,
                    "reveal_p": task.reveal_p,
                    "radar_p": task.radar_p,
                    "allow_backward": task.allow_backward,
                    "base_seed": task.seed,
                    "game_index": game_index,
                    "sunk": bool(res.sunk),
                    "turns": int(res.turns),
                    "shells": int(res.shells),
                    "decision_time_s": float(res.decision_time),
                    "belief_entries": belief_entries,
                    "table_memory_bytes": memory_bytes,
                }
            )
        if entropy_sum is not None and entropy_count is not None and res.entropies:
            values = np.asarray(res.entropies[: cfg.max_turns], dtype=np.float64)
            entropy_sum[: values.size] += values
            entropy_count[: values.size] += 1

    stats = summarise_setting(
        shells=shells,
        turns=turns,
        sunk=sunk,
        decision_times=times,
        k=cfg.k,
        max_turns=cfg.max_turns,
        belief_entries=belief_entries,
        table_memory_bytes=memory_bytes,
    )
    row: dict[str, Any] = {
        "experiment": task.experiment,
        "sweep": task.sweep,
        "sweep_value": task.sweep_value,
        "sweep_value_num": "" if task.sweep_value_num is None else task.sweep_value_num,
        "agent_label": task.label(),
        "agent": task.agent,
        "assumed_model": task.assumed_model(cfg),
        "enemy": task.enemy,
        "mode": task.mode,
        "n": cfg.n,
        "k": cfg.k,
        "ship_hp": cfg.ship_hp,
        "max_turns": cfg.max_turns,
        "reveal_p": cfg.reveal_p,
        "radar_p": cfg.radar_p,
        "allow_backward": cfg.allow_backward,
        "base_seed": task.seed,
        **stats,
    }
    return {
        "row": row,
        "per_game": per_game,
        "entropy_sum": entropy_sum,
        "entropy_count": entropy_count,
    }


def run_tasks(
    tasks: Sequence[Task],
    workers: int,
    progress_label: str = "tasks",
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run tasks in parallel (or inline when ``workers <= 1``), order preserved."""
    results: list[dict[str, Any]] = []
    total = len(tasks)
    start = time.perf_counter()

    def report(done: int) -> None:
        if verbose and (done == total or done % max(1, total // 20) == 0):
            elapsed = time.perf_counter() - start
            print(
                f"[{progress_label}] {done}/{total} settings "
                f"({elapsed:.1f}s elapsed)",
                flush=True,
            )

    if workers <= 1 or total <= 1:
        for i, task in enumerate(tasks, 1):
            results.append(_run_task(task))
            report(i)
        return results

    methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("fork" if "fork" in methods else "spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for i, result in enumerate(pool.map(_run_task, tasks, chunksize=1), 1):
            results.append(result)
            report(i)
    return results


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
def _format_cell(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        if isinstance(value, float) and np.isnan(value):
            return ""
        return f"{float(value):.10g}"
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]], columns: Sequence[str]) -> None:
    """Write dictionaries to CSV with a fixed column order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _format_cell(row.get(c, "")) for c in columns})


# ---------------------------------------------------------------------------
# Task builders
# ---------------------------------------------------------------------------
def build_exp1_main_tasks(seed: int, games: int, p3_tolerance: float = 0.05) -> list[Task]:
    """6 agents x 3 enemies x 2 modes = 36 settings."""
    tasks: list[Task] = []
    for agent in AGENTS:
        for enemy in ENEMIES:
            for mode in ("A", "B"):
                tasks.append(
                    Task(
                        experiment="exp1_main",
                        agent=agent,
                        enemy=enemy,
                        mode=mode,
                        seed=seed,
                        n_games=games,
                        p3_tolerance=p3_tolerance,
                        record_entropy=agent in BELIEF_AGENTS,
                        record_games=True,
                    )
                )
    return tasks


def build_exp1_mismatch_tasks(seed: int, games: int, p3_tolerance: float = 0.05) -> list[Task]:
    """P2 assuming E0/E1/E2 against each real E0/E1/E2, in both modes = 18."""
    tasks: list[Task] = []
    for assumed in ENEMIES:
        for enemy in ENEMIES:
            for mode in ("A", "B"):
                tasks.append(
                    Task(
                        experiment="exp1_mismatch",
                        agent="P2",
                        assumed_enemy=assumed,
                        enemy=enemy,
                        mode=mode,
                        seed=seed,
                        n_games=games,
                        p3_tolerance=p3_tolerance,
                        record_games=True,
                    )
                )
    return tasks


#: Sweep definitions: name -> list of (label, numeric value, config overrides).
def sweep_definitions() -> list[tuple[str, list[tuple[str, float, dict[str, Any]]]]]:
    """One-factor sweeps of Experiment 2 (22 sweep points in total)."""
    return [
        (
            "ship_hp",
            [(str(hp), float(hp), {"ship_hp": hp}) for hp in (1, 2, 3, 4, 5)],
        ),
        ("k", [(str(k), float(k), {"k": k}) for k in (1, 3, 5)]),
        (
            "reveal_p",
            [
                ("0", 0.0, {"reveal_p": 0.0}),
                ("1/30", DEFAULT_REVEAL_P, {"reveal_p": DEFAULT_REVEAL_P}),
                ("0.1", 0.1, {"reveal_p": 0.1}),
                ("0.2", 0.2, {"reveal_p": 0.2}),
            ],
        ),
        (
            "allow_backward",
            [
                ("off", 0.0, {"allow_backward": False}),
                ("on", 1.0, {"allow_backward": True}),
            ],
        ),
        ("n", [(str(n), float(n), {"n": n}) for n in (8, 10, 12)]),
        (
            "radar_p",
            [
                ("0.0", 0.0, {"radar_p": 0.0, "mode": "B"}),
                ("0.5", 0.5, {"radar_p": 0.5, "mode": "B"}),
                ("0.7", 0.7, {"radar_p": 0.7, "mode": "B"}),
                ("0.9", 0.9, {"radar_p": 0.9, "mode": "B"}),
                ("1.0", 1.0, {"radar_p": 1.0, "mode": "B"}),
            ],
        ),
    ]


def build_exp2_tasks(
    seed: int, games: int, agents: Sequence[str] = SWEEP_AGENTS, p3_tolerance: float = 0.05
) -> list[Task]:
    """Sweeps over agents x enemies for every sweep point (9 settings each)."""
    tasks: list[Task] = []
    for sweep, points in sweep_definitions():
        for label, numeric, overrides in points:
            overrides = dict(overrides)
            mode = overrides.pop("mode", "A")
            for agent in agents:
                for enemy in ENEMIES:
                    tasks.append(
                        Task(
                            experiment="exp2_sweep",
                            sweep=sweep,
                            sweep_value=label,
                            sweep_value_num=numeric,
                            agent=agent,
                            enemy=enemy,
                            mode=mode,
                            seed=seed,
                            n_games=games,
                            p3_tolerance=p3_tolerance,
                            record_entropy=False,
                            record_games=False,
                            **overrides,
                        )
                    )
    return tasks


def build_reveal_failure_tasks(
    seed: int, games: int, assume_enemy: str = "E2", p3_tolerance: float = 0.05
) -> list[Task]:
    """reveal_p = 0 runs for all agents (the 1/30 side comes from Exp 1)."""
    tasks: list[Task] = []
    for agent in AGENTS:
        for enemy in ENEMIES:
            tasks.append(
                Task(
                    experiment="failure_reveal0",
                    agent=agent,
                    enemy=enemy,
                    mode="A",
                    reveal_p=0.0,
                    seed=seed,
                    n_games=games,
                    p3_tolerance=p3_tolerance,
                    record_games=False,
                )
            )
    return tasks


# ---------------------------------------------------------------------------
# Entropy trajectories
# ---------------------------------------------------------------------------
def build_entropy_rows(
    tasks: Sequence[Task], results: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Aggregate per-turn mean belief entropy for the exp1 main belief tasks."""
    rows: list[dict[str, Any]] = []
    for task, result in zip(tasks, results):
        if not task.record_entropy:
            continue
        counts = result["entropy_count"]
        sums = result["entropy_sum"]
        for turn in range(len(counts)):
            if counts[turn] == 0:
                break
            rows.append(
                {
                    "agent_label": task.label(),
                    "agent": task.agent,
                    "enemy": task.enemy,
                    "mode": task.mode,
                    "turn": turn + 1,
                    "mean_entropy": float(sums[turn] / counts[turn]),
                    "n_games": int(counts[turn]),
                }
            )
    return rows


ENTROPY_COLUMNS = ["agent_label", "agent", "enemy", "mode", "turn", "mean_entropy", "n_games"]


# ---------------------------------------------------------------------------
# Balanced summary (Experiment 2)
# ---------------------------------------------------------------------------
BALANCED_COLUMNS = [
    "sweep",
    "sweep_value",
    "sweep_value_num",
    "mode",
    "p2_mean_shells",
    "p2_mean_turns",
    "p2_success_rate",
    "b1_mean_shells",
    "b2_mean_shells",
    "baseline_best_agent",
    "baseline_best_mean_shells",
    "baseline_best_success_rate",
    "improvement",
    "score",
    "qualifies",
    "selected",
]


def _mean_over_enemies(
    rows: Sequence[dict[str, Any]], agent: str, metric: str
) -> float:
    values = [
        float(r[metric]) for r in rows if r["agent"] == agent
    ]
    return float(np.mean(values)) if values else float("nan")


def build_balanced_summary(sweep_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank sweep points by a transparent "best-balanced" criterion.

    For each sweep value, averages over real enemies E0/E1/E2 and compares the
    matched belief agent P2 with the better of the two baselines B1/B2.

    * ``improvement = 1 - P2_shells / best_baseline_shells`` (higher is better)
    * ``score = improvement * min(1, P2_mean_turns / 10)``: rewards a clear
      advantage while penalising trivially short games.
    * ``qualifies`` requires P2 to win at least 90 % of games, to keep games
      non-trivial (mean turns >= 8), the best baseline not to be trivially
      successful (success rate <= 0.97) and improvement >= 15 %.

    Within each sweep the qualifying point with the highest score is marked
    ``selected``.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in sweep_rows:
        key = (str(row["sweep"]), str(row["sweep_value"]))
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for (sweep, value), rows in groups.items():
        mode = str(rows[0]["mode"])
        numeric = float(rows[0]["sweep_value_num"]) if rows[0]["sweep_value_num"] != "" else float("nan")
        p2_shells = _mean_over_enemies(rows, "P2", "mean_shells")
        p2_turns = _mean_over_enemies(rows, "P2", "mean_turns")
        p2_success = _mean_over_enemies(rows, "P2", "success_rate")
        b1_shells = _mean_over_enemies(rows, "B1", "mean_shells")
        b2_shells = _mean_over_enemies(rows, "B2", "mean_shells")
        b1_success = _mean_over_enemies(rows, "B1", "success_rate")
        b2_success = _mean_over_enemies(rows, "B2", "success_rate")
        if b1_shells <= b2_shells:
            base_agent, base_shells, base_success = "B1", b1_shells, b1_success
        else:
            base_agent, base_shells, base_success = "B2", b2_shells, b2_success
        improvement = 1.0 - p2_shells / base_shells if base_shells > 0 else 0.0
        score = improvement * min(1.0, p2_turns / 10.0)
        qualifies = bool(
            p2_success >= 0.90
            and p2_turns >= 8.0
            and base_success <= 0.97
            and improvement >= 0.15
        )
        summary.append(
            {
                "sweep": sweep,
                "sweep_value": value,
                "sweep_value_num": numeric,
                "mode": mode,
                "p2_mean_shells": p2_shells,
                "p2_mean_turns": p2_turns,
                "p2_success_rate": p2_success,
                "b1_mean_shells": b1_shells,
                "b2_mean_shells": b2_shells,
                "baseline_best_agent": base_agent,
                "baseline_best_mean_shells": base_shells,
                "baseline_best_success_rate": base_success,
                "improvement": improvement,
                "score": score,
                "qualifies": qualifies,
                "selected": False,
            }
        )

    # Select the best-balanced point inside each sweep.
    for sweep in dict.fromkeys(r["sweep"] for r in summary):
        cands = [r for r in summary if r["sweep"] == sweep]
        qualified = [r for r in cands if r["qualifies"]]
        pool = qualified if qualified else cands
        best = max(pool, key=lambda r: (float(r["score"]), float(r["improvement"])))
        best["selected"] = True
    return summary


# ---------------------------------------------------------------------------
# Spatial-cost growth table
# ---------------------------------------------------------------------------
SPATIAL_COLUMNS = [
    "n",
    "cells",
    "states",
    "valid_states",
    "legal_transitions",
    "transition_table_bytes",
    "geometry_table_bytes",
    "table_memory_bytes",
    "belief_bytes",
    "n_games",
    "total_turns",
    "mean_shells",
    "time_per_turn_ms",
    "time_per_game_ms",
]


def compute_spatial_cost(
    seed: int = DEFAULT_SEED,
    board_sizes: Sequence[int] = (6, 8, 10, 12, 14, 16, 20),
    games_per_size: int = 120,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Measure table memory and P2 decision time for growing boards (P2 vs E1)."""
    rows: list[dict[str, Any]] = []
    for n in board_sizes:
        cfg = Config(
            n=n, k=3, ship_hp=3, max_turns=60, mode="A", agent="P2", enemy="E1", seed=seed
        )
        tables = get_tables(n, cfg.allow_backward)
        transition_bytes = int(
            tables.next_state.nbytes
            + tables.valid.nbytes
            + tables.next_state_t.nbytes
            + sum(a.nbytes for a in tables.src_idx)
            + sum(a.nbytes for a in tables.dst_idx)
            + tables.flat_src.nbytes
            + tables.flat_dst.nbytes
            + tables.flat_action.nbytes
        )
        total_bytes = table_memory_bytes(tables)
        geometry_bytes = total_bytes - transition_bytes
        total_turns = 0
        total_time = 0.0
        shells = 0
        for g in range(games_per_size):
            res = play_game(cfg, seed=seed, game_index=g)
            total_turns += res.turns
            total_time += res.decision_time
            shells += res.shells
        row = {
            "n": n,
            "cells": n * n,
            "states": tables.num_states,
            "valid_states": tables.num_valid_states,
            "legal_transitions": int(tables.flat_src.size),
            "transition_table_bytes": transition_bytes,
            "geometry_table_bytes": geometry_bytes,
            "table_memory_bytes": total_bytes,
            "belief_bytes": tables.num_states * 8,
            "n_games": games_per_size,
            "total_turns": total_turns,
            "mean_shells": shells / games_per_size,
            "time_per_turn_ms": total_time / max(total_turns, 1) * 1000.0,
            "time_per_game_ms": total_time / games_per_size * 1000.0,
        }
        rows.append(row)
        if verbose:
            print(
                f"[spatial] n={n:2d} states={tables.num_states:4d} "
                f"table={total_bytes / 1024:.1f} KiB "
                f"time/turn={row['time_per_turn_ms']:.3f} ms",
                flush=True,
            )
    return rows


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def _print_top_rows(rows: Sequence[dict[str, Any]], label: str, limit: int = 5) -> None:
    print(f"\n{label}")
    for r in rows[:limit]:
        print(
            f"  {r['agent_label']:6s} vs {r['enemy']} {r['mode']} "
            f"shells={float(r['mean_shells']):6.1f} "
            f"success={float(r['success_rate']):.3f} "
            f"turns={float(r['mean_turns']):5.1f}"
        )


def run_experiments(args: argparse.Namespace) -> None:
    """Execute the selected experiments and write all outputs."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)
    games = int(args.games)
    sweep_games = int(args.sweep_games) if args.sweep_games is not None else games
    workers = max(1, int(args.workers))
    only = args.only
    t_start = time.perf_counter()

    print(
        f"Battleship experiments: seed={seed}, games={games}, "
        f"sweep_games={sweep_games}, workers={workers}, out={out_dir}",
        flush=True,
    )

    exp1_main_rows: list[dict[str, Any]] = []
    exp1_mismatch_rows: list[dict[str, Any]] = []

    # ---------------- Experiment 1 ----------------
    if only in ("all", "exp1"):
        main_tasks = build_exp1_main_tasks(seed, games, args.p3_tolerance)
        main_results = run_tasks(main_tasks, workers, "exp1-main", verbose=not args.quiet)
        exp1_main_rows = [res["row"] for res in main_results]
        write_csv(out_dir / "exp1_main.csv", exp1_main_rows, AGGREGATE_COLUMNS)

        entropy_rows = build_entropy_rows(main_tasks, main_results)
        write_csv(out_dir / "belief_entropy.csv", entropy_rows, ENTROPY_COLUMNS)
        game_rows = [
            row
            for res in main_results
            if res["per_game"]
            for row in res["per_game"]
        ]
        mismatch_tasks = build_exp1_mismatch_tasks(seed, games, args.p3_tolerance)
        mismatch_results = run_tasks(
            mismatch_tasks, workers, "exp1-mismatch", verbose=not args.quiet
        )
        exp1_mismatch_rows = [res["row"] for res in mismatch_results]
        for res in mismatch_results:
            if res["per_game"]:
                game_rows.extend(res["per_game"])
        write_csv(out_dir / "exp1_mismatch.csv", exp1_mismatch_rows, AGGREGATE_COLUMNS)
        write_csv(out_dir / "exp1_games.csv", game_rows, PER_GAME_COLUMNS)
        print(
            f"Experiment 1 done: {len(exp1_main_rows)} main + "
            f"{len(exp1_mismatch_rows)} mismatch settings, "
            f"{len(game_rows)} per-game records.",
            flush=True,
        )

    # ---------------- Experiment 2 ----------------
    if only in ("all", "exp2"):
        sweep_tasks = build_exp2_tasks(seed, sweep_games, SWEEP_AGENTS, args.p3_tolerance)
        sweep_results = run_tasks(sweep_tasks, workers, "exp2-sweep", verbose=not args.quiet)
        sweep_rows = [res["row"] for res in sweep_results]
        write_csv(out_dir / "exp2_sweeps.csv", sweep_rows, AGGREGATE_COLUMNS)
        balanced_rows = build_balanced_summary(sweep_rows)
        write_csv(out_dir / "balanced_summary.csv", balanced_rows, BALANCED_COLUMNS)
        chosen = [r for r in balanced_rows if r["selected"]]
        print(
            f"Experiment 2 done: {len(sweep_rows)} sweep settings, "
            f"{len(chosen)} balanced selections.",
            flush=True,
        )
        for r in chosen:
            print(
                f"  selected {r['sweep']}={r['sweep_value']} ({r['mode']}): "
                f"P2 shells={float(r['p2_mean_shells']):.1f}, "
                f"best baseline={float(r['baseline_best_mean_shells']):.1f} "
                f"({r['baseline_best_agent']}), "
                f"improvement={float(r['improvement']) * 100:.1f}%, "
                f"P2 turns={float(r['p2_mean_turns']):.1f}",
                flush=True,
            )

    # ---------------- Spatial cost growth table ----------------
    if only in ("all", "spatial", "exp2"):
        spatial_rows = compute_spatial_cost(seed, verbose=not args.quiet)
        write_csv(out_dir / "spatial_cost.csv", spatial_rows, SPATIAL_COLUMNS)
        print("Spatial-cost table written.", flush=True)

    # ---------------- Plots (matplotlib only imported here) ----------------
    if not args.skip_plots:
        from . import plots

        made = plots.make_all_plots(out_dir)
        print(f"Plots written: {len(made)} files.", flush=True)

    print(
        f"All requested experiments finished in {time.perf_counter() - t_start:.1f}s.",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m battleship.experiments",
        description="Headless experiment runner for the battleship project.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1000,
        help="number of games per setting for Experiment 1 (default: 1000)",
    )
    parser.add_argument(
        "--sweep-games",
        type=int,
        default=None,
        help="number of games per setting for Experiment 2 sweeps "
        "(default: same as --games)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="number of worker processes (default: CPU count)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="base seed")
    parser.add_argument(
        "--out", type=str, default="results", help="output directory for CSVs and plots"
    )
    parser.add_argument(
        "--only",
        choices=("all", "exp1", "exp2", "spatial"),
        default="all",
        help="run only one part (default: all)",
    )
    parser.add_argument(
        "--p3-tolerance",
        type=float,
        default=0.05,
        help="P3 nearly-equal marginal tolerance (default: 0.05)",
    )
    parser.add_argument("--skip-plots", action="store_true", help="do not make figures")
    parser.add_argument("--quiet", action="store_true", help="less progress output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games must be >= 1")
    if args.sweep_games is not None and args.sweep_games < 1:
        parser.error("--sweep-games must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    run_experiments(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
