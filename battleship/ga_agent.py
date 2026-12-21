"""Genetic Algorithm agent (Week 14: Genetic Algorithms).

The chromosome is a small weight vector for a cell-scoring heuristic over
three easy-to-explain features:

``prior``    probability that a uniformly random ship placement covers a cell
``contact``  closeness to the last hit / revealed ship cell
``parity``   checkerboard parity preference (one colour = 1, the other = 0)

The GA evolves the weights by selection, arithmetic crossover and mutation.
Fitness is the negative mean number of shells needed to sink the enemy in a
small batch of seeded games (fewer shells = higher fitness).

The agent loads the evolved weights from ``results/ga_genome.json``.  Run
``python -m battleship.ga_agent --train`` to evolve and save a new genome;
without a saved file the agent falls back to sensible default weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .agent_base import (
    Agent,
    hit_miss_cells,
    revealed_cells,
    top_k_cells,
)
from .game import Observation

FEATURE_NAMES: tuple[str, ...] = ("prior", "contact", "parity")

#: Sensible fallback weights (prior, contact, parity); always sum to one.
DEFAULT_GENOME: tuple[float, float, float] = (0.55, 0.35, 0.10)

_GENOME_PATH = Path(__file__).resolve().parent.parent / "results" / "ga_genome.json"
_GENOME_CACHE: tuple[float, ...] | None = None
_PRIOR_CACHE: dict[int, np.ndarray] = {}


# ---------------------------------------------------------------------------
# Genetic operators (pure functions, easy to unit-test)
# ---------------------------------------------------------------------------
def normalise_genome(genome: Sequence[float]) -> tuple[float, ...]:
    """Clip weights to be positive and rescale them to sum to one."""
    values = np.maximum(np.asarray(genome, dtype=np.float64), 1e-4)
    total = float(values.sum())
    if total <= 0.0:
        return DEFAULT_GENOME
    return tuple(float(v / total) for v in values)


def random_genome(rng: np.random.Generator) -> tuple[float, ...]:
    """Random point on the weight simplex."""
    return normalise_genome(rng.random(len(FEATURE_NAMES)))


def crossover(
    parent_a: Sequence[float],
    parent_b: Sequence[float],
    rng: np.random.Generator,
) -> tuple[float, ...]:
    """Arithmetic crossover: blend the two parents with one random ratio."""
    alpha = float(rng.random())
    child = [
        alpha * float(a) + (1.0 - alpha) * float(b)
        for a, b in zip(parent_a, parent_b)
    ]
    return normalise_genome(child)


def mutate(
    genome: Sequence[float],
    rng: np.random.Generator,
    rate: float = 0.5,
    sigma: float = 0.12,
) -> tuple[float, ...]:
    """Add small Gaussian noise to each gene with probability ``rate``."""
    genes = [float(g) for g in genome]
    for i in range(len(genes)):
        if rng.random() < rate:
            genes[i] += float(rng.normal(0.0, sigma))
    return normalise_genome(genes)


def _static_prior(tables) -> np.ndarray:
    """Per-cell probability that a uniformly random valid state covers it."""
    key = id(tables)
    cached = _PRIOR_CACHE.get(key)
    if cached is None:
        cover = tables.cover[tables.valid_state].astype(np.float64)
        prior = cover.mean(axis=0)
        peak = float(prior.max())
        if peak > 0.0:
            prior = prior / peak
        cached = prior
        _PRIOR_CACHE[key] = cached
    return cached


def feature_matrix(
    tables,
    anchor: Sequence[int] | None,
    genome: Sequence[float] | None = None,
) -> np.ndarray:
    """Build the ``(num_cells, 3)`` feature matrix for every cell."""
    num_cells = tables.num_cells
    prior = _static_prior(tables)

    if anchor:
        dmin = tables.dist_matrix[:, list(anchor)].min(axis=1).astype(np.float64)
        contact = 1.0 / (1.0 + dmin)
    else:
        contact = np.zeros(num_cells, dtype=np.float64)

    parity = np.array(
        [1.0 if (r + c) % 2 == 0 else 0.0 for r in range(tables.n) for c in range(tables.n)],
        dtype=np.float64,
    )
    return np.column_stack([prior, contact, parity])


def heuristic_scores(
    tables,
    anchor: Sequence[int] | None,
    shot_cells: set[int],
    genome: Sequence[float],
) -> np.ndarray:
    """Score every cell with the genome weights; shot cells score -inf."""
    features = feature_matrix(tables, anchor, genome)
    weights = np.asarray(normalise_genome(genome), dtype=np.float64)
    scores = features @ weights
    for cell in shot_cells:
        if 0 <= cell < tables.num_cells:
            scores[cell] = -np.inf
    if np.isfinite(scores).any():
        return scores
    # Every cell was already shot: allow re-shooting with the raw scores.
    return features @ weights


# ---------------------------------------------------------------------------
# Genome persistence
# ---------------------------------------------------------------------------
def load_genome(path: Path | None = None) -> tuple[float, ...]:
    """Load the evolved genome, falling back to ``DEFAULT_GENOME``."""
    global _GENOME_CACHE
    if path is None and _GENOME_CACHE is not None:
        return _GENOME_CACHE
    target = path or _GENOME_PATH
    genome: tuple[float, ...] = DEFAULT_GENOME
    try:
        raw: Any = json.loads(target.read_text(encoding="utf-8"))
        values = raw.get("genome", raw) if isinstance(raw, dict) else raw
        if isinstance(values, list) and len(values) == len(FEATURE_NAMES):
            genome = normalise_genome(values)
    except (OSError, ValueError, TypeError):
        genome = DEFAULT_GENOME
    genome = normalise_genome(genome)
    if path is None:
        _GENOME_CACHE = genome
    return genome


def save_genome(
    genome: Sequence[float],
    path: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write the genome (and optional training metadata) as JSON."""
    global _GENOME_CACHE
    target = path or _GENOME_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "feature_names": list(FEATURE_NAMES),
        "genome": [round(float(v), 6) for v in normalise_genome(genome)],
        **(metadata or {}),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if path is None:
        _GENOME_CACHE = tuple(float(v) for v in payload["genome"])
    return target


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class GAAgent(Agent):
    name = "GA"

    def __init__(self, config, tables, rng, genome: Sequence[float] | None = None) -> None:
        super().__init__(config, tables, rng)
        self.genome = normalise_genome(genome) if genome is not None else load_genome()
        self.anchor: tuple[int, ...] | None = None
        self.shot_cells: set[int] = set()
        self.last_scores: np.ndarray | None = None

    @property
    def status_text(self) -> str:
        weights = " / ".join(f"{w:.2f}" for w in self.genome)
        target = "contact tracked" if self.anchor else "no contact yet"
        return (
            f"GA heuristic weights (prior/contact/parity) = {weights} · "
            f"{target} · shots {len(self.shot_cells)}"
        )

    def choose_salvo(self) -> list[int]:
        scores = heuristic_scores(
            self.tables, self.anchor, self.shot_cells, self.genome
        )
        self.last_scores = scores
        chosen = top_k_cells(scores, self.config.k, self.rng)
        self.shot_cells.update(chosen)
        return chosen

    def observe(self, obs: Observation) -> None:
        hits, _misses = hit_miss_cells(obs)
        if obs.reveal is not None:
            self.anchor = tuple(revealed_cells(self.tables, obs.reveal))
        elif hits:
            self.anchor = tuple(hits)


# ---------------------------------------------------------------------------
# Training / evolution
# ---------------------------------------------------------------------------
def evaluate_genome(
    genome: Sequence[float],
    *,
    games: int = 6,
    seed: int = 12345,
    n: int = 8,
    k: int = 3,
    enemy: str = "E1",
    max_turns: int = 40,
) -> float:
    """Fitness = negative mean shells over seeded games (higher is better)."""
    from .config import Config
    from .game import STREAM_AGENT
    from .match import Match
    from .transitions import get_tables

    cfg = Config(
        n=n, k=k, ship_hp=3, max_turns=max_turns, mode="A",
        agent="GA", enemy=enemy, seed=seed,
    )
    tables = get_tables(n, cfg.allow_backward)
    total_shells = 0
    for game_index in range(games):
        match = Match(cfg, seed=seed, game_index=game_index)
        match.agent = GAAgent(cfg, tables, match.rngs[STREAM_AGENT], genome=genome)
        while not match.done:
            match.step()
        total_shells += match.shells
    # Lower mean shells -> higher fitness.
    return -float(total_shells) / max(int(games), 1)


def evolve_genome(
    *,
    population_size: int = 8,
    generations: int = 5,
    games: int = 4,
    seed: int = 12345,
    n: int = 8,
    k: int = 3,
    enemy: str = "E1",
    max_turns: int = 40,
) -> tuple[tuple[float, ...], list[dict[str, Any]]]:
    """Run a small generational GA and return ``(best_genome, history)``."""
    rng = np.random.default_rng(seed)
    population = [random_genome(rng) for _ in range(max(2, population_size))]
    population[0] = DEFAULT_GENOME
    history: list[dict[str, Any]] = []
    best_genome = population[0]
    best_fitness = -float("inf")

    for generation in range(generations):
        scored = [
            (
                evaluate_genome(
                    genome, games=games, seed=seed, n=n, k=k,
                    enemy=enemy, max_turns=max_turns,
                ),
                genome,
            )
            for genome in population
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        if scored[0][0] > best_fitness:
            best_fitness = scored[0][0]
            best_genome = scored[0][1]
        history.append(
            {
                "generation": generation + 1,
                "best_fitness": scored[0][0],
                "mean_fitness": float(np.mean([s[0] for s in scored])),
                "best_genome": list(scored[0][1]),
            }
        )
        # Elitism: keep the two best genomes unchanged.
        next_population = [scored[0][1], scored[1][1]]
        while len(next_population) < len(population):
            parent_a = _tournament(scored, rng)
            parent_b = _tournament(scored, rng)
            child = mutate(crossover(parent_a, parent_b, rng), rng)
            next_population.append(child)
        population = next_population[: len(population)]
    return best_genome, history


def _tournament(
    scored: Sequence[tuple[float, tuple[float, ...]]],
    rng: np.random.Generator,
    size: int = 3,
) -> tuple[float, ...]:
    picks = rng.integers(0, len(scored), size=min(size, len(scored)))
    best = max((scored[int(i)] for i in picks), key=lambda pair: pair[0])
    return best[1]


def train(
    population: int = 8,
    generations: int = 5,
    games: int = 4,
    seed: int = 12345,
    n: int = 8,
    k: int = 3,
    enemy: str = "E1",
    out: Path | None = None,
) -> tuple[Path, tuple[float, ...], list[dict[str, Any]]]:
    """Evolve a genome and save it to ``results/ga_genome.json``."""
    best, history = evolve_genome(
        population_size=population,
        generations=generations,
        games=games,
        seed=seed,
        n=n,
        k=k,
        enemy=enemy,
    )
    metadata = {
        "training": {
            "population": population,
            "generations": generations,
            "games_per_genome": games,
            "seed": seed,
            "n": n,
            "k": k,
            "enemy": enemy,
            "best_fitness": history[-1]["best_fitness"] if history else None,
        }
    }
    path = save_genome(best, out, metadata)
    return path, best, history


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evolve the Battleship GA agent heuristic."
    )
    parser.add_argument("--train", action="store_true", help="run the GA and save genome")
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--enemy", choices=("E0", "E1", "E2"), default="E1")
    args = parser.parse_args(argv)
    if args.train:
        path, best, history = train(
            population=args.population,
            generations=args.generations,
            games=args.games,
            seed=args.seed,
            n=args.n,
            k=args.k,
            enemy=args.enemy,
        )
        print(f"Best genome: {best}")
        print(f"Saved to {path}")
        for row in history:
            print(
                f"  generation {row['generation']}: "
                f"best={row['best_fitness']:.2f} mean={row['mean_fitness']:.2f}"
            )
    else:
        print(f"Loaded genome: {load_genome()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_GENOME",
    "FEATURE_NAMES",
    "GAAgent",
    "crossover",
    "evaluate_genome",
    "evolve_genome",
    "feature_matrix",
    "heuristic_scores",
    "load_genome",
    "mutate",
    "normalise_genome",
    "random_genome",
    "save_genome",
    "train",
]
