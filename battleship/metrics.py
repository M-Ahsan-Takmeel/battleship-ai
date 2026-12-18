"""Statistics helpers used by the experiment runner and reports.

All functions are pure (numpy / stdlib only) so they can be unit-tested
without running games.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

#: Two-sided 95 % normal quantile.
Z_95: float = 1.959963984540054


def wilson_interval(
    successes: int, n: int, z: float = Z_95
) -> tuple[float, float]:
    """Wilson score interval for a binomial success rate.

    Better behaved than the normal approximation when the rate is near 0 or 1
    (which happens for belief agents that almost always sink the ship).
    """
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denom
    )
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_ci95(values: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Return ``(mean, ci95_low, ci95_high)`` using the normal approximation.

    ``ci = mean +/- 1.96 * std(ddof=1) / sqrt(n)``.  With fewer than two
    samples the half-width is 0.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    mean = float(arr.mean())
    if n == 1:
        return (mean, mean, mean)
    std = float(arr.std(ddof=1))
    half = Z_95 * std / math.sqrt(n)
    return (mean, mean - half, mean + half)


def summarise_setting(
    shells: Sequence[float] | np.ndarray,
    turns: Sequence[int] | np.ndarray,
    sunk: Sequence[bool] | np.ndarray,
    decision_times: Sequence[float] | np.ndarray,
    k: int,
    max_turns: int,
    belief_entries: int,
    table_memory_bytes: int,
) -> dict[str, float | int]:
    """Aggregate per-game records of one experiment setting.

    Parameters
    ----------
    shells:
        Shells fired per game.  A failed game is counted as costing
        ``max_turns * k`` (which equals the shells actually fired when the
        turn limit is reached; the ``where`` makes the rule explicit).
    turns:
        Turns played per game.
    sunk:
        Whether the ship was sunk per game.
    decision_times:
        Total agent decision time per game in **seconds** (choose + observe).
    k, max_turns:
        Salvo size and turn limit.
    belief_entries, table_memory_bytes:
        Size of the agent's belief vector (``4*n*n`` or 0 for baselines) and
        bytes used by the precomputed tables.
    """
    shells_arr = np.asarray(shells, dtype=np.float64)
    turns_arr = np.asarray(turns, dtype=np.float64)
    sunk_arr = np.asarray(sunk, dtype=bool)
    times_arr = np.asarray(decision_times, dtype=np.float64)
    n = int(shells_arr.size)
    if n == 0:
        raise ValueError("cannot summarise an empty setting")

    # Failed games are charged max_turns * k shells (the turn-limit cost).
    cost = np.where(sunk_arr, shells_arr, float(max_turns * k))
    mean_shells, ci_low, ci_high = mean_ci95(cost)
    std_shells = float(cost.std(ddof=1)) if n > 1 else 0.0
    successes = int(sunk_arr.sum())
    win_low, win_high = wilson_interval(successes, n)
    total_turns = float(turns_arr.sum())
    total_time = float(times_arr.sum())

    return {
        "n_games": n,
        "mean_shells": mean_shells,
        "std_shells": std_shells,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "median_shells": float(np.median(cost)),
        "mean_turns": float(turns_arr.mean()),
        "std_turns": float(turns_arr.std(ddof=1)) if n > 1 else 0.0,
        "successes": successes,
        "success_rate": successes / n,
        "wilson_low": win_low,
        "wilson_high": win_high,
        "time_per_turn_ms": (total_time / total_turns * 1000.0)
        if total_turns > 0
        else 0.0,
        "time_per_game_ms": total_time / n * 1000.0,
        "belief_entries": int(belief_entries),
        "table_memory_bytes": int(table_memory_bytes),
    }


def normalised_entropy(entropy_bits: float, num_states: int) -> float:
    """Entropy divided by the maximum entropy ``log2(num_states)``."""
    if num_states <= 1:
        return 0.0
    return float(entropy_bits / math.log2(num_states))


def difference_ci(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> tuple[float, float, float]:
    """Mean of ``a`` minus mean of ``b`` with an independent-samples 95 % CI."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    diff = float(a_arr.mean() - b_arr.mean())
    if a_arr.size < 2 or b_arr.size < 2:
        return (diff, diff, diff)
    var = a_arr.var(ddof=1) / a_arr.size + b_arr.var(ddof=1) / b_arr.size
    half = Z_95 * math.sqrt(var)
    return (diff, diff - half, diff + half)


__all__ = [
    "Z_95",
    "difference_ci",
    "mean_ci95",
    "normalised_entropy",
    "summarise_setting",
    "wilson_interval",
]
