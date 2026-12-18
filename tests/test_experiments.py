"""Tests for statistics helpers, experiment task builders, CSV/plots and failure analysis."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from battleship import experiments, failure_analysis, plots
from battleship.config import AGENTS, DEFAULT_REVEAL_P, ENEMIES
from battleship.experiments import (
    Task,
    _run_task,
    build_balanced_summary,
    build_exp1_main_tasks,
    build_exp1_mismatch_tasks,
    build_exp2_tasks,
    sweep_definitions,
    write_csv,
)
from battleship.metrics import (
    difference_ci,
    mean_ci95,
    normalised_entropy,
    summarise_setting,
    wilson_interval,
)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_wilson_interval_known_values() -> None:
    low, high = wilson_interval(50, 100)
    # Classic Wilson 95 % interval for 50/100: about (0.4038, 0.5962).
    assert low == pytest.approx(0.4038, abs=2e-3)
    assert high == pytest.approx(0.5962, abs=2e-3)
    # All successes: lower bound below 1, upper bound clipped to 1.
    low, high = wilson_interval(100, 100)
    assert 0.9 < low < 1.0
    assert high == 1.0
    # Zero trials returns the whole interval.
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mean_ci95_and_difference_ci() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, low, high = mean_ci95(values)
    assert mean == pytest.approx(3.0)
    assert low < mean < high
    assert high - mean == pytest.approx(mean - low)
    assert mean_ci95([4.2]) == (4.2, 4.2, 4.2)
    assert math.isnan(mean_ci95([])[0])

    diff, low, high = difference_ci([10.0, 12.0, 11.0], [5.0, 6.0, 7.0])
    assert diff == pytest.approx(5.0)
    assert low < diff < high


def test_summarise_setting_charges_failures_max_turns_times_k() -> None:
    stats = summarise_setting(
        shells=[12, 18, 60],  # third game failed at limit
        turns=[4, 6, 20],
        sunk=[True, True, False],
        decision_times=[0.01, 0.02, 0.03],  # seconds
        k=3,
        max_turns=20,
        belief_entries=400,
        table_memory_bytes=1234,
    )
    # Failed game is charged 20*3 = 60 shells, not its recorded value.
    assert stats["mean_shells"] == pytest.approx(30.0)
    assert stats["median_shells"] == pytest.approx(18.0)
    assert stats["successes"] == 2
    assert stats["success_rate"] == pytest.approx(2 / 3)
    assert stats["wilson_low"] < stats["success_rate"] < stats["wilson_high"]
    assert stats["mean_turns"] == pytest.approx(10.0)
    # time_per_turn_ms = total decision time / total turns * 1000
    assert stats["time_per_turn_ms"] == pytest.approx(0.06 / 30 * 1000)
    assert stats["time_per_game_ms"] == pytest.approx(0.06 / 3 * 1000)
    assert stats["belief_entries"] == 400
    assert stats["table_memory_bytes"] == 1234
    assert stats["n_games"] == 3


def test_summarise_setting_uses_actual_shells_for_failures_too() -> None:
    # A failure with fewer shells than max_turns*k (not possible in the engine
    # but the rule should still apply consistently) is charged the limit cost.
    stats = summarise_setting(
        shells=[9],
        turns=[20],
        sunk=[False],
        decision_times=[0.0],
        k=3,
        max_turns=20,
        belief_entries=0,
        table_memory_bytes=0,
    )
    assert stats["mean_shells"] == pytest.approx(60.0)


def test_normalised_entropy() -> None:
    assert normalised_entropy(0.0, 8) == 0.0
    assert normalised_entropy(3.0, 8) == pytest.approx(1.0)
    assert normalised_entropy(5.0, 1) == 0.0


# ---------------------------------------------------------------------------
# Task builders
# ---------------------------------------------------------------------------
def test_exp1_task_counts_and_parameters() -> None:
    main = build_exp1_main_tasks(seed=11, games=5)
    assert len(main) == len(AGENTS) * len(ENEMIES) * 2
    assert all(t.experiment == "exp1_main" for t in main)
    assert all(t.n_games == 5 and t.seed == 11 for t in main)
    cfg = main[0].config()
    assert cfg.seed == 11
    # All combinations of agent / enemy / mode are present exactly once.
    combos = {(t.agent, t.enemy, t.mode) for t in main}
    assert len(combos) == len(main)
    for agent in AGENTS:
        for enemy in ENEMIES:
            for mode in ("A", "B"):
                assert (agent, enemy, mode) in combos

    mismatch = build_exp1_mismatch_tasks(seed=11, games=7)
    assert len(mismatch) == len(ENEMIES) * len(ENEMIES) * 2
    assert all(t.agent == "P2" and t.assumed_enemy is not None for t in mismatch)
    labels = {t.label() for t in mismatch}
    assert "P2" in labels  # matched rows have no suffix
    assert "P2@E1" in labels
    # Mismatch label uses @assumed only when different from real enemy.
    row = next(t for t in mismatch if t.assumed_enemy == "E0" and t.enemy == "E2")
    assert row.label() == "P2@E0"
    assert row.config().effective_assumed_enemy == "E0"


def test_exp2_task_counts() -> None:
    defs = sweep_definitions()
    points = sum(len(points) for _, points in defs)
    assert points == 5 + 3 + 4 + 2 + 3 + 5
    tasks = build_exp2_tasks(seed=11, games=4)
    assert len(tasks) == points * len(experiments.SWEEP_AGENTS) * len(ENEMIES)
    # Radar sweep runs in Mode B, everything else in Mode A.
    radar = [t for t in tasks if t.sweep == "radar_p"]
    assert radar and all(t.mode == "B" for t in radar)
    non_radar = [t for t in tasks if t.sweep != "radar_p"]
    assert all(t.mode == "A" for t in non_radar)
    # sweep overrides land in Config.
    hp5 = next(t for t in tasks if t.sweep == "ship_hp" and t.sweep_value == "5")
    assert hp5.config().ship_hp == 5
    assert hp5.assumed_model(hp5.config()) in ("E0", "E1", "E2", "none", "")
    reveal0 = next(t for t in tasks if t.sweep == "reveal_p" and t.sweep_value == "0")
    assert reveal0.config().reveal_p == 0.0
    assert DEFAULT_REVEAL_P > 0


def test_worker_is_deterministic_and_schema_complete() -> None:
    task = Task(
        experiment="unit",
        agent="P2",
        enemy="E1",
        mode="A",
        n=6,
        k=2,
        ship_hp=2,
        max_turns=15,
        seed=5,
        n_games=3,
        record_entropy=True,
        record_games=True,
    )
    a = _run_task(task)
    b = _run_task(task)
    # Outcomes and counts are deterministic; wall-clock timings are not.
    timing_fields = {"time_per_turn_ms", "time_per_game_ms"}
    assert {k: v for k, v in a["row"].items() if k not in timing_fields} == {
        k: v for k, v in b["row"].items() if k not in timing_fields
    }
    assert len(a["per_game"]) == 3
    assert len(b["per_game"]) == 3
    assert a["per_game"][0]["game_index"] == 0
    for column in experiments.AGGREGATE_COLUMNS:
        assert column in a["row"]
    for column in experiments.PER_GAME_COLUMNS:
        assert column in a["per_game"][0]
    # Belief entries = 4*n^2 for belief agents, 0 for baselines.
    assert a["row"]["belief_entries"] == 4 * 6 * 6
    base = _run_task(Task(experiment="unit", agent="B1", enemy="E0", mode="A", n=6, k=2, ship_hp=2, max_turns=15, seed=5, n_games=2))
    assert base["row"]["belief_entries"] == 0
    assert base["row"]["assumed_model"] == ""
    # Entropy sums: at least one decision recorded per game.
    assert float(np.sum(a["entropy_count"])) == sum(r["turns"] for r in a["per_game"])


def test_p2_is_matched_when_task_assumes_default() -> None:
    cfg = Task(experiment="unit", agent="P2", enemy="E2").config()
    assert cfg.effective_assumed_enemy == "E2"
    task = Task(experiment="unit", agent="P2", enemy="E2")
    assert task.assumed_model(cfg) == "E2"
    task_m = Task(experiment="unit", agent="P2", enemy="E2", assumed_enemy="E0")
    assert task_m.label() == "P2@E0"
    assert task_m.assumed_model(task_m.config()) == "E0"


# ---------------------------------------------------------------------------
# Balanced summary
# ---------------------------------------------------------------------------
def _sweep_row(
    sweep: str,
    value: str,
    agent: str,
    enemy: str,
    shells: float,
    success: float = 0.99,
    turns: float = 10.0,
    numeric: float = 0.0,
    mode: str = "A",
) -> dict:
    return {
        "sweep": sweep,
        "sweep_value": value,
        "sweep_value_num": numeric,
        "agent": agent,
        "enemy": enemy,
        "mode": mode,
        "mean_shells": shells,
        "success_rate": success,
        "mean_turns": turns,
    }


def test_balanced_summary_selects_highest_qualifying_score() -> None:
    rows = []
    # Sweep "x": P2=20 vs baseline 100, 10 turns -> improvement 80 %, qualifies.
    # Point "a" has P2=40 -> improvement 60 %, point "b" P2=20 -> 80 %.
    for value, p2 in (("a", 40.0), ("b", 20.0)):
        for enemy in ENEMIES:
            rows.append(_sweep_row("x", value, "B1", enemy, 100.0, success=0.9))
            rows.append(_sweep_row("x", value, "B2", enemy, 150.0, success=0.9))
            rows.append(_sweep_row("x", value, "P2", enemy, p2, success=0.99, turns=10.0))
    summary = build_balanced_summary(rows)
    by_value = {r["sweep_value"]: r for r in summary}
    assert by_value["a"]["improvement"] == pytest.approx(0.6)
    assert by_value["b"]["improvement"] == pytest.approx(0.8)
    assert by_value["b"]["selected"] is True
    assert by_value["a"]["selected"] is False
    # Score penalises trivially short games (turns < 10).
    rows_short = [
        _sweep_row("x", "b", "B1", "E0", 100.0, success=0.5),
        _sweep_row("x", "b", "B2", "E0", 150.0, success=0.5),
        _sweep_row("x", "b", "P2", "E0", 20.0, success=0.99, turns=2.0),
    ]
    short = build_balanced_summary(rows_short)[0]
    assert short["score"] == pytest.approx(0.8 * 0.2)
    assert short["qualifies"] is False
    assert short["selected"] is True  # fallback when nothing qualifies


# ---------------------------------------------------------------------------
# CSV & plots
# ---------------------------------------------------------------------------
def test_write_csv_and_plots(tmp_path: Path) -> None:
    main_rows = []
    for agent in ("B1", "B2", "P2"):
        for enemy in ENEMIES:
            for mode in ("A", "B"):
                main_rows.append(
                    {
                        "experiment": "exp1_main",
                        "agent": agent,
                        "enemy": enemy,
                        "mode": mode,
                        "mean_shells": 20.0 if agent == "P2" else 100.0,
                        "time_per_turn_ms": 0.5,
                        "time_per_game_ms": 5.0,
                    }
                )
    mismatch_rows = []
    for assumed in ENEMIES:
        for enemy in ENEMIES:
            for mode in ("A", "B"):
                mismatch_rows.append(
                    {
                        "experiment": "exp1_mismatch",
                        "assumed_model": assumed,
                        "enemy": enemy,
                        "mode": mode,
                        "mean_shells": 20.0 if assumed == enemy else 40.0,
                    }
                )
    sweep_rows = []
    for sweep, points in (("ship_hp", [("1", 1.0), ("2", 2.0)]), ("k", [("1", 1.0), ("3", 3.0)])):
        for label, num in points:
            for agent in ("B1", "B2", "P2"):
                for enemy in ENEMIES:
                    sweep_rows.append(
                        {
                            "sweep": sweep,
                            "sweep_value": label,
                            "sweep_value_num": num,
                            "agent": agent,
                            "enemy": enemy,
                            "mode": "A",
                            "mean_shells": 30.0,
                        }
                    )
    entropy_rows = [
        {"agent": agent, "enemy": "E2", "mode": "A", "turn": t, "mean_entropy": 9.0 - 0.5 * t}
        for agent in ("P0", "P2")
        for t in (1, 2, 3)
    ]
    spatial_rows = [
        {"n": n, "table_memory_bytes": 1000 * n * n, "time_per_turn_ms": 0.1 * n}
        for n in (8, 10, 12)
    ]
    streak_rows = [
        {
            "agent": "P2",
            "enemy": "E2",
            "mode": "A",
            "miss_streak": s,
            "mean_entropy": 6.0 + 0.1 * s,
            "uniform_entropy": 8.5,
        }
        for s in (1, 2, 3)
    ]
    tol_rows = [
        {"agent": agent, "p3_tolerance": tol, "mean_shells": 20 + 100 * tol}
        for agent in ("P2", "P3")
        for tol in ((0.0,) if agent == "P2" else (0.0, 0.05, 0.1))
    ]
    reveal_rows = [
        {"agent": agent, "enemy": enemy, "improvement_shells": 1.0}
        for agent in ("B1", "P2")
        for enemy in ENEMIES
    ]
    write_csv(tmp_path / "exp1_main.csv", main_rows, ["experiment", "agent", "enemy", "mode", "mean_shells", "time_per_turn_ms", "time_per_game_ms"])
    write_csv(tmp_path / "exp1_mismatch.csv", mismatch_rows, ["experiment", "assumed_model", "enemy", "mode", "mean_shells"])
    write_csv(tmp_path / "exp2_sweeps.csv", sweep_rows, ["sweep", "sweep_value", "sweep_value_num", "agent", "enemy", "mode", "mean_shells"])
    write_csv(tmp_path / "belief_entropy.csv", entropy_rows, ["agent", "enemy", "mode", "turn", "mean_entropy"])
    write_csv(tmp_path / "spatial_cost.csv", spatial_rows, ["n", "table_memory_bytes", "time_per_turn_ms"])
    write_csv(tmp_path / "entropy_miss_streaks.csv", streak_rows, ["agent", "enemy", "mode", "miss_streak", "mean_entropy", "uniform_entropy"])
    write_csv(tmp_path / "p3_tolerance_sweep.csv", tol_rows, ["agent", "p3_tolerance", "mean_shells"])
    write_csv(tmp_path / "failure_reveal_help.csv", reveal_rows, ["agent", "enemy", "improvement_shells"])

    written = plots.make_all_plots(tmp_path)
    names = {p.name for p in written}
    assert names == {
        "shells_by_agent_enemy.png",
        "mismatch_matrix.png",
        "sweep_curves.png",
        "decision_time.png",
        "belief_entropy.png",
        "spatial_cost.png",
        "entropy_miss_streaks.png",
        "p3_tolerance.png",
        "reveal_help.png",
    }
    for path in written:
        assert path.exists() and path.stat().st_size > 1000
    # Empty directory is harmless.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert plots.make_all_plots(empty) == []


# ---------------------------------------------------------------------------
# Failure analysis helpers
# ---------------------------------------------------------------------------
def test_failure_analyse_mismatch_extra_shells() -> None:
    rows = []
    for mode in ("A",):
        for enemy in ENEMIES:
            for assumed in ENEMIES:
                rows.append(
                    {
                        "mode": mode,
                        "assumed_model": assumed,
                        "enemy": enemy,
                        "n_games": 100,
                        "mean_shells": 20.0 if assumed == enemy else 35.0,
                        "success_rate": 1.0 if assumed == enemy else 0.8,
                    }
                )
    out = failure_analysis.analyse_mismatch(rows)
    assert len(out) == 9
    matched = [r for r in out if r["matched"]]
    assert len(matched) == 3
    assert all(r["extra_shells"] == pytest.approx(0.0) for r in matched)
    wrong = [r for r in out if not r["matched"]]
    assert all(r["extra_shells"] == pytest.approx(15.0) for r in wrong)


def test_failure_reveal_help_rows_paired_and_ci() -> None:
    results = []
    for reveal_p in (0.0, DEFAULT_REVEAL_P):
        per_game = []
        for i in range(5):
            # Reveal saves exactly 3 shells in every paired game.
            shells = 30 + i
            per_game.append(
                {
                    "game_index": i,
                    "shells": shells if reveal_p == 0.0 else shells - 3,
                    "sunk": True,
                    "turns": 10,
                }
            )
        results.append(
            {
                "row": {"agent": "P2", "enemy": "E2", "reveal_p": reveal_p},
                "per_game": per_game,
            }
        )
    rows = failure_analysis.build_reveal_help_rows(results)
    assert len(rows) == 1
    row = rows[0]
    assert row["n_games"] == 5
    assert row["shells_no_reveal"] == pytest.approx(32.0)
    assert row["shells_with_reveal"] == pytest.approx(29.0)
    assert row["improvement_shells"] == pytest.approx(3.0)
    # Identical paired differences have a zero-width CI.
    assert row["ci95_low"] == pytest.approx(3.0)
    assert row["ci95_high"] == pytest.approx(3.0)


def test_failure_entropy_streak_simulation() -> None:
    from battleship.config import Config

    cfg = Config(n=5, k=1, ship_hp=10, max_turns=10, mode="A", enemy="E2", reveal_p=0.0, seed=1)
    rows, games = failure_analysis.simulate_entropy_after_misses(cfg, games=4, seed=1, agent="P2")
    assert len(games) == 4
    assert rows, "expected at least one miss streak observation"
    assert all(1 <= int(r["miss_streak"]) <= failure_analysis.MAX_STREAK_BUCKET for r in rows)
    assert all(0.0 <= float(r["normalised_entropy"]) <= 1.01 for r in rows)
    assert all(int(r["n_observations"]) > 0 for r in rows)
    uniform = rows[0]["uniform_entropy"]
    assert uniform == pytest.approx(math.log2(4 * 5 * 5 - 4 * 5))  # 4n(n-1) valid states


def test_failure_report_text_contains_sections() -> None:
    text = failure_analysis.build_report_text(
        mismatch=[
            {
                "mode": "A",
                "assumed_model": "E0",
                "enemy": "E1",
                "matched": False,
                "mean_shells": 40.0,
                "extra_shells": 10.0,
                "success_rate": 0.9,
            }
        ],
        e2_rows=[
            {"agent": "P2", "enemy": "E2", "mode": "A", "mean_shells": 20.0, "success_rate": 1.0, "mean_turns": 7.0}
        ],
        tolerance_rows=[
            {"agent": "P3", "p3_tolerance": 0.05, "mean_shells": 25.0, "success_rate": 1.0}
        ],
        streak_rows=[
            {"agent": "P2", "enemy": "E2", "miss_streak": 1, "mean_entropy": 6.0, "uniform_entropy": 8.49},
            {"agent": "P2", "enemy": "E2", "miss_streak": 15, "mean_entropy": 8.1, "uniform_entropy": 8.49},
        ],
        reveal_rows=[
            {"agent": "P2", "enemy": "E0", "improvement_shells": 2.0},
            {"agent": "P2", "enemy": "E1", "improvement_shells": 1.0},
            {"agent": "P2", "enemy": "E2", "improvement_shells": 0.0},
        ],
        games=100,
    )
    assert "1) Wrong assumed movement model" in text
    assert "2) E2 vs P2 vs P3" in text
    assert "3) Belief entropy" in text
    assert "4) Benefit of reveal_p" in text
    assert "100" in text
