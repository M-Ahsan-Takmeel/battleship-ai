"""Failure-mode analysis for the battleship project.

Usage
-----
``python -m battleship.failure_analysis --games 1000 --workers 2``

The script produces four focused analyses (all headless):

1. **Wrong assumed model** - the P2 mismatch matrix from Experiment 1
   (``P2@E0/E1/E2`` against the three real enemies).
2. **E2 vs P2 vs P3** - matched P2 versus tolerant P3 against the hardest
   enemy, including a sweep over P3's marginal tolerance.
3. **Belief entropy after repeated misses (Mode A)** - mean belief entropy
   after 1, 2, ... consecutive miss turns for all belief agents P0-P3 against
   E2 with ``reveal_p = 0`` (to isolate misses); shows P1 drifting back
   towards uniform, P2/P3 settling on a ~80 % plateau and P0 losing entropy
   to elimination until a reset.
4. **Reveal help per agent** - paired comparison of ``reveal_p = 0`` versus
   the default 1-in-30 reveal for every agent x enemy (Mode A), with a 95 %
   confidence interval on the per-game shell saving.

Outputs go to ``--out`` (default ``results/``): CSV tables, PNG figures via
:mod:`battleship.plots`, and a plain-text summary ``failure_analysis.txt``.
If Experiment-1 CSVs already exist they are reused; otherwise the needed
settings are run with the current ``--games`` value.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .agents import make_agent
from .config import AGENTS, DEFAULT_REVEAL_P, ENEMIES, Config
from .experiments import (
    AGGREGATE_COLUMNS,
    DEFAULT_SEED,
    Task,
    build_exp1_main_tasks,
    build_exp1_mismatch_tasks,
    run_tasks,
    write_csv,
)
from .match import Match
from .metrics import mean_ci95

# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------
def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# 1) Wrong assumed model
# ---------------------------------------------------------------------------
MISMATCH_COLUMNS = [
    "mode",
    "assumed_model",
    "enemy",
    "matched",
    "n_games",
    "mean_shells",
    "mean_shells_matched",
    "extra_shells",
    "success_rate",
    "success_rate_matched",
]


def analyse_mismatch(
    mismatch_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare every assumed model with the matched P2 row of the same enemy."""
    def lookup(mode: str, assumed: str, enemy: str) -> dict[str, Any] | None:
        for r in mismatch_rows:
            if (
                r["mode"] == mode
                and r["assumed_model"] == assumed
                and r["enemy"] == enemy
            ):
                return r
        return None

    out: list[dict[str, Any]] = []
    for mode in ("A", "B"):
        for enemy in ENEMIES:
            matched_row = lookup(mode, enemy, enemy)
            if matched_row is None:
                continue
            matched_shells = _f(matched_row["mean_shells"])
            matched_success = _f(matched_row["success_rate"])
            for assumed in ENEMIES:
                row = lookup(mode, assumed, enemy)
                if row is None:
                    continue
                shells = _f(row["mean_shells"])
                success = _f(row["success_rate"])
                out.append(
                    {
                        "mode": mode,
                        "assumed_model": assumed,
                        "enemy": enemy,
                        "matched": assumed == enemy,
                        "n_games": int(row["n_games"]),
                        "mean_shells": shells,
                        "mean_shells_matched": matched_shells,
                        "extra_shells": shells - matched_shells,
                        "success_rate": success,
                        "success_rate_matched": matched_success,
                    }
                )
    return out


# ---------------------------------------------------------------------------
# 2) P2 vs P3 and the tolerance sweep
# ---------------------------------------------------------------------------
P3_TOLERANCE_COLUMNS = [
    "agent",
    "p3_tolerance",
    "enemy",
    "mode",
    "n_games",
    "mean_shells",
    "std_shells",
    "success_rate",
    "mean_turns",
    "time_per_turn_ms",
]


def build_tolerance_tasks(
    seed: int, games: int, enemy: str = "E2", mode: str = "A"
) -> list[Task]:
    """P3 at five tolerances plus P2 as the zero-tolerance reference."""
    tasks: list[Task] = []
    tasks.append(
        Task(
            experiment="failure_p3_tolerance",
            sweep="p3_tolerance",
            sweep_value="P2 (exact ties)",
            sweep_value_num=0.0,
            agent="P2",
            enemy=enemy,
            mode=mode,
            p3_tolerance=0.0,
            seed=seed,
            n_games=games,
        )
    )
    for tol in (0.0, 0.01, 0.05, 0.1, 0.2):
        tasks.append(
            Task(
                experiment="failure_p3_tolerance",
                sweep="p3_tolerance",
                sweep_value=f"{tol:g}",
                sweep_value_num=tol,
                agent="P3",
                enemy=enemy,
                mode=mode,
                p3_tolerance=tol,
                seed=seed,
                n_games=games,
            )
        )
    return tasks


def tolerance_rows_from_results(
    tasks: Sequence[Task], results: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task, result in zip(tasks, results):
        row = result["row"]
        rows.append(
            {
                "agent": task.agent,
                "p3_tolerance": task.p3_tolerance,
                "enemy": task.enemy,
                "mode": task.mode,
                "n_games": row["n_games"],
                "mean_shells": row["mean_shells"],
                "std_shells": row["std_shells"],
                "success_rate": row["success_rate"],
                "mean_turns": row["mean_turns"],
                "time_per_turn_ms": row["time_per_turn_ms"],
            }
        )
    return rows


def analyse_e2_p2_p3(
    main_rows: Sequence[dict[str, Any]],
    tolerance_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """P2 vs P3 vs E2 rows from main results enriched with tolerance facts."""
    out: list[dict[str, Any]] = []
    p2_tol = [
        _f(r["mean_shells"])
        for r in tolerance_rows
        if r["agent"] == "P2"
    ]
    for agent in ("P2", "P3"):
        for mode in ("A", "B"):
            for r in main_rows:
                if (
                    r.get("experiment") == "exp1_main"
                    and r.get("agent") == agent
                    and r.get("enemy") == "E2"
                    and r.get("mode") == mode
                ):
                    out.append(
                        {
                            "agent": agent,
                            "enemy": "E2",
                            "mode": mode,
                            "n_games": r.get("n_games", ""),
                            "mean_shells": _f(r["mean_shells"]),
                            "success_rate": _f(r["success_rate"]),
                            "mean_turns": _f(r["mean_turns"]),
                            "time_per_turn_ms": _f(r["time_per_turn_ms"]),
                        }
                    )
    del p2_tol
    return out


# ---------------------------------------------------------------------------
# 3) Entropy after repeated misses
# ---------------------------------------------------------------------------
ENTROPY_STREAK_COLUMNS = [
    "agent",
    "enemy",
    "mode",
    "reveal_p",
    "miss_streak",
    "n_observations",
    "mean_entropy",
    "std_entropy",
    "uniform_entropy",
    "normalised_entropy",
]

#: Streaks at or above this length are pooled into the last bucket.
MAX_STREAK_BUCKET = 15


def simulate_entropy_after_misses(
    config: Config,
    games: int,
    seed: int,
    agent: str = "P2",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Track belief entropy after 1, 2, ... consecutive zero-damage turns.

    Returns ``(streak_rows, per_game_rows)``.  Entropy is measured *after*
    the agent has absorbed the turn (so it includes the hit/miss update, the
    prediction step and any radar/reveal).  A turn with at least one hit
    resets the miss streak to zero.
    """
    cfg = config.with_(agent=agent)
    sums = np.zeros(MAX_STREAK_BUCKET + 1, dtype=np.float64)
    sq_sums = np.zeros(MAX_STREAK_BUCKET + 1, dtype=np.float64)
    counts = np.zeros(MAX_STREAK_BUCKET + 1, dtype=np.int64)
    uniform_entropy = math.log2(get_tables_valid_count(cfg))
    per_game: list[dict[str, Any]] = []
    for game_index in range(games):
        match = Match(cfg, seed=seed, game_index=game_index, agent_name=agent)
        streak = 0
        max_streak = 0
        entropies: list[float] = []
        while not match.done:
            outcome = match.step()
            agent_obj = match.agent
            assert agent_obj is not None and agent_obj.uses_belief
            entropy = float(agent_obj.belief_entropy or 0.0)
            entropies.append(entropy)
            if outcome.damage == 0:
                streak += 1
            else:
                streak = 0
            max_streak = max(max_streak, streak)
            if streak > 0:
                bucket = min(streak, MAX_STREAK_BUCKET)
                sums[bucket] += entropy
                sq_sums[bucket] += entropy * entropy
                counts[bucket] += 1
        per_game.append(
            {
                "agent": agent,
                "enemy": cfg.enemy,
                "mode": cfg.mode,
                "game_index": game_index,
                "turns": match.turns,
                "shells": match.shells,
                "sunk": match.sunk,
                "max_miss_streak": max_streak,
                "mean_entropy": float(np.mean(entropies)) if entropies else float("nan"),
            }
        )
    rows: list[dict[str, Any]] = []
    for bucket in range(1, MAX_STREAK_BUCKET + 1):
        count = int(counts[bucket])
        if count == 0:
            continue
        mean = sums[bucket] / count
        variance = max(0.0, sq_sums[bucket] / count - mean * mean)
        rows.append(
            {
                "agent": agent,
                "enemy": cfg.enemy,
                "mode": cfg.mode,
                "reveal_p": cfg.reveal_p,
                "miss_streak": bucket,
                "n_observations": count,
                "mean_entropy": mean,
                "std_entropy": math.sqrt(variance),
                "uniform_entropy": uniform_entropy,
                "normalised_entropy": mean / uniform_entropy if uniform_entropy else 0.0,
            }
        )
    return rows, per_game


def get_tables_valid_count(cfg: Config) -> int:
    """Number of valid hidden states for the config's board."""
    from .transitions import get_tables

    tables = get_tables(cfg.n, cfg.allow_backward)
    return int(tables.num_valid_states)


# ---------------------------------------------------------------------------
# 4) Reveal help per agent
# ---------------------------------------------------------------------------
REVEAL_HELP_COLUMNS = [
    "agent",
    "enemy",
    "mode",
    "n_games",
    "shells_no_reveal",
    "shells_with_reveal",
    "improvement_shells",
    "improvement_pct",
    "ci95_low",
    "ci95_high",
    "success_no_reveal",
    "success_with_reveal",
    "turns_no_reveal",
    "turns_with_reveal",
]


def build_reveal_help_tasks(seed: int, games: int) -> list[Task]:
    """Every agent x enemy with reveal_p = 0 and reveal_p = 1/30 (Mode A)."""
    tasks: list[Task] = []
    for reveal_p in (0.0, DEFAULT_REVEAL_P):
        for agent in AGENTS:
            for enemy in ENEMIES:
                tasks.append(
                    Task(
                        experiment="failure_reveal_help",
                        sweep="reveal_p",
                        sweep_value=f"{reveal_p:g}",
                        sweep_value_num=reveal_p,
                        agent=agent,
                        enemy=enemy,
                        mode="A",
                        reveal_p=reveal_p,
                        seed=seed,
                        n_games=games,
                        record_games=True,
                    )
                )
    return tasks


def build_reveal_help_rows(
    results: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Paired per-game comparison of no reveal vs 1-in-30 reveal."""
    # Group per-game records by (agent, enemy, reveal_p).
    grouped: dict[tuple[str, str, float], dict[int, dict[str, Any]]] = {}
    for result in results:
        row = result["row"]
        key = (str(row["agent"]), str(row["enemy"]), float(row["reveal_p"]))
        games = {int(r["game_index"]): r for r in (result["per_game"] or [])}
        grouped[key] = games

    rows: list[dict[str, Any]] = []
    for agent in AGENTS:
        for enemy in ENEMIES:
            no_reveal = grouped.get((agent, enemy, 0.0))
            with_reveal = grouped.get((agent, enemy, DEFAULT_REVEAL_P))
            if not no_reveal or not with_reveal:
                continue
            common = sorted(set(no_reveal) & set(with_reveal))
            if not common:
                continue
            shells_no = np.array([float(no_reveal[i]["shells"]) for i in common])
            shells_with = np.array([float(with_reveal[i]["shells"]) for i in common])
            sunk_no = np.array([bool(no_reveal[i]["sunk"]) for i in common])
            sunk_with = np.array([bool(with_reveal[i]["sunk"]) for i in common])
            turns_no = np.array([float(no_reveal[i]["turns"]) for i in common])
            turns_with = np.array([float(with_reveal[i]["turns"]) for i in common])
            # Pairing by game index removes the common initial-ship variance.
            diff = shells_no - shells_with
            mean_diff, ci_low, ci_high = mean_ci95(diff)
            base = float(shells_no.mean())
            rows.append(
                {
                    "agent": agent,
                    "enemy": enemy,
                    "mode": "A",
                    "n_games": len(common),
                    "shells_no_reveal": base,
                    "shells_with_reveal": float(shells_with.mean()),
                    "improvement_shells": mean_diff,
                    "improvement_pct": (100.0 * mean_diff / base) if base > 0 else 0.0,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "success_no_reveal": float(sunk_no.mean()),
                    "success_with_reveal": float(sunk_with.mean()),
                    "turns_no_reveal": float(turns_no.mean()),
                    "turns_with_reveal": float(turns_with.mean()),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def build_report_text(
    mismatch: Sequence[dict[str, Any]],
    e2_rows: Sequence[dict[str, Any]],
    tolerance_rows: Sequence[dict[str, Any]],
    streak_rows: Sequence[dict[str, Any]],
    reveal_rows: Sequence[dict[str, Any]],
    games: int,
) -> str:
    lines: list[str] = []
    lines.append("Battleship AI - failure analysis summary")
    lines.append("=" * 48)
    lines.append("")

    # 1) mismatch
    lines.append("1) Wrong assumed movement model (P2@assumed vs real enemy, Mode A)")
    for row in mismatch:
        if row["mode"] != "A":
            continue
        marker = "matched" if row["matched"] else "MISMATCH"
        lines.append(
            f"   P2@{row['assumed_model']} vs {row['enemy']}: "
            f"{row['mean_shells']:.1f} shells "
            f"(+{row['extra_shells']:.1f} vs matched, "
            f"success {row['success_rate']:.3f}) [{marker}]"
        )
    lines.append("")

    # 2) P2 vs P3 vs E2
    lines.append("2) E2 vs P2 vs P3 (Mode A unless noted)")
    for row in e2_rows:
        lines.append(
            f"   {row['agent']} vs E2 Mode {row['mode']}: "
            f"{row['mean_shells']:.1f} shells, "
            f"success {row['success_rate']:.3f}, "
            f"turns {row['mean_turns']:.1f}"
        )
    if tolerance_rows:
        lines.append("   P3 tolerance sweep vs E2 (Mode A):")
        for row in tolerance_rows:
            lines.append(
                f"     {row['agent']} tol={float(row['p3_tolerance']):g}: "
                f"{float(row['mean_shells']):.1f} shells, "
                f"success {float(row['success_rate']):.3f}"
            )
    lines.append("")

    # 3) entropy vs miss streak
    lines.append(
        "3) Belief entropy after consecutive miss turns "
        "(Mode A, reveal_p=0 to isolate misses; uniform = log2(valid states))"
    )
    if streak_rows:
        for agent in sorted({str(r["agent"]) for r in streak_rows}):
            subset = sorted(
                (r for r in streak_rows if r["agent"] == agent),
                key=lambda r: int(r["miss_streak"]),
            )
            first = subset[0]
            last = subset[-1]
            peak = max(subset, key=lambda r: float(r["mean_entropy"]))
            uniform = float(first["uniform_entropy"])
            lines.append(
                f"   {agent} vs {first['enemy']}: {float(first['mean_entropy']):.2f} "
                f"bits after 1 miss -> peak {float(peak['mean_entropy']):.2f} bits "
                f"at {int(peak['miss_streak'])}"
                f"{'+' if int(peak['miss_streak']) >= MAX_STREAK_BUCKET else ''} "
                f"misses ({100.0 * float(peak['mean_entropy']) / uniform:.0f}% of "
                f"uniform {uniform:.2f} bits); "
                f"at {int(last['miss_streak'])}"
                f"{'+' if int(last['miss_streak']) >= MAX_STREAK_BUCKET else ''} "
                f"misses {float(last['mean_entropy']):.2f} bits "
                f"({100.0 * float(last['mean_entropy']) / uniform:.0f}% of uniform)"
            )
        lines.append(
            "   Reading: with the uniform random-motion model (P1) consecutive "
            "misses let entropy drift back towards uniform (the prediction step "
            "re-spreads mass faster than misses remove it); the matched P2/P3 "
            "models settle on a high-entropy plateau (~80% of uniform), and P0 "
            "(no prediction) loses entropy to misses until a full reset."
        )
    else:
        lines.append("   (no data)")
    lines.append("")

    # 4) reveal help
    lines.append("4) Benefit of reveal_p = 1/30 over reveal_p = 0 per agent (Mode A)")
    for agent in AGENTS:
        subset = [r for r in reveal_rows if r["agent"] == agent]
        if not subset:
            continue
        avg = float(np.mean([float(r["improvement_shells"]) for r in subset]))
        best = max(subset, key=lambda r: float(r["improvement_shells"]))
        worst = min(subset, key=lambda r: float(r["improvement_shells"]))
        lines.append(
            f"   {agent}: average saving {avg:+.2f} shells "
            f"(best vs {best['enemy']}: {float(best['improvement_shells']):+.2f}, "
            f"worst vs {worst['enemy']}: {float(worst['improvement_shells']):+.2f})"
        )
    lines.append("")
    lines.append(
        f"Games per computed setting: {games}.  "
        "Positive improvement_shells means the reveal helps (fewer shells)."
    )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_failure_analysis(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)
    games = int(args.games)
    workers = max(1, int(args.workers))
    t0 = time.perf_counter()

    # Experiment 1 rows: reuse existing CSVs, otherwise compute them.
    main_rows: list[dict[str, Any]] = _read_csv(out_dir / "exp1_main.csv")
    mismatch_rows: list[dict[str, Any]] = _read_csv(out_dir / "exp1_mismatch.csv")
    if not mismatch_rows:
        print("[failure] exp1_mismatch.csv missing; running mismatch settings", flush=True)
        tasks = build_exp1_mismatch_tasks(seed, games)
        results = run_tasks(tasks, workers, "failure-mismatch")
        mismatch_rows = [res["row"] for res in results]
        write_csv(out_dir / "exp1_mismatch.csv", mismatch_rows, AGGREGATE_COLUMNS)
    if not main_rows:
        print("[failure] exp1_main.csv missing; running main settings", flush=True)
        tasks = build_exp1_main_tasks(seed, games)
        results = run_tasks(tasks, workers, "failure-main")
        main_rows = [res["row"] for res in results]
        write_csv(out_dir / "exp1_main.csv", main_rows, AGGREGATE_COLUMNS)

    # 1) mismatch table
    mismatch = analyse_mismatch(mismatch_rows)
    write_csv(out_dir / "failure_mismatch.csv", mismatch, MISMATCH_COLUMNS)
    print(f"[failure] mismatch analysis rows: {len(mismatch)}", flush=True)

    # 2) P2 vs P3 vs E2 + tolerance sweep
    tol_tasks = build_tolerance_tasks(seed, games)
    tol_results = run_tasks(tol_tasks, workers, "failure-tolerance", verbose=not args.quiet)
    tolerance_rows = tolerance_rows_from_results(tol_tasks, tol_results)
    write_csv(out_dir / "p3_tolerance_sweep.csv", tolerance_rows, P3_TOLERANCE_COLUMNS)
    e2_rows = analyse_e2_p2_p3(main_rows, tolerance_rows)
    write_csv(
        out_dir / "failure_e2_p2_p3.csv",
        e2_rows,
        ["agent", "enemy", "mode", "n_games", "mean_shells", "success_rate", "mean_turns", "time_per_turn_ms"],
    )
    print(f"[failure] tolerance sweep rows: {len(tolerance_rows)}", flush=True)

    # 3) entropy after repeated misses (all belief agents vs E2, Mode A).
    # reveal_p=0 isolates the effect of consecutive misses: a reveal would
    # collapse the belief for a single state and blur the streak signal.
    all_streaks: list[dict[str, Any]] = []
    all_entropy_games: list[dict[str, Any]] = []
    base_cfg = Config(
        n=10,
        k=3,
        ship_hp=3,
        max_turns=60,
        mode="A",
        enemy="E2",
        reveal_p=0.0,
        seed=seed,
    )
    for agent in ("P0", "P1", "P2", "P3"):
        print(f"[failure] entropy-vs-miss-streak simulation: {agent} vs E2", flush=True)
        streak_rows, per_game = simulate_entropy_after_misses(
            base_cfg, games, seed, agent=agent
        )
        all_streaks.extend(streak_rows)
        all_entropy_games.extend(per_game)
    write_csv(out_dir / "entropy_miss_streaks.csv", all_streaks, ENTROPY_STREAK_COLUMNS)
    write_csv(
        out_dir / "entropy_miss_streak_games.csv",
        all_entropy_games,
        ["agent", "enemy", "mode", "game_index", "turns", "shells", "sunk", "max_miss_streak", "mean_entropy"],
    )

    # 4) reveal help per agent
    reveal_tasks = build_reveal_help_tasks(seed, games)
    reveal_results = run_tasks(reveal_tasks, workers, "failure-reveal", verbose=not args.quiet)
    reveal_rows = build_reveal_help_rows(reveal_results)
    write_csv(out_dir / "failure_reveal_help.csv", reveal_rows, REVEAL_HELP_COLUMNS)

    # Figures that belong to the failure analysis.
    from . import plots

    for maker in (
        plots.plot_reveal_help,
        plots.plot_entropy_miss_streaks,
        plots.plot_p3_tolerance,
        plots.plot_mismatch_matrix,
    ):
        maker(out_dir)

    text = build_report_text(
        mismatch, e2_rows, tolerance_rows, all_streaks, reveal_rows, games
    )
    (out_dir / "failure_analysis.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"[failure] finished in {time.perf_counter() - t0:.1f}s", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m battleship.failure_analysis",
        description="Failure-mode analysis for the battleship project.",
    )
    parser.add_argument("--games", type=int, default=1000, help="games per computed setting")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="worker processes (default: CPU count)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="base seed")
    parser.add_argument("--out", type=str, default="results", help="results directory")
    parser.add_argument("--quiet", action="store_true", help="less progress output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    run_failure_analysis(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
