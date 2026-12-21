"""Enemy models, shared belief propagation and radar helpers.

There is exactly **one** function that turns the enemy rules into action
probabilities: :func:`action_probabilities`.  The environment samples the real
ship's move from it, and the belief-tracking agents push their belief through
the same function (for their assumed enemy model).  Therefore the matched
model ``HMM`` uses exactly the transition kernel that generated the data.

Enemy rules (all move uniformly at random when no salvo has been seen yet)
---------------------------------------------------------------------------
``E0`` Drifter
    Uniform over all legal actions.
``E1`` Dodger
    With probability 0.25 a uniformly random legal action; otherwise greedy:
    choose the legal action whose resulting ship position (head + tail) has
    the largest total Manhattan distance from the cells of the *last* salvo
    (ties split evenly).
``E2`` Cautious
    With probability 0.15 a uniformly random legal action; otherwise greedy
    with respect to the cells of the *last three* salvos (distance of a
    position = distance(head) + distance(tail), where distance(cell) is the
    Manhattan distance to the nearest fired-at cell among those salvos).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import ENEMIES
from .geometry import BACKWARD, neighbors_of_cell
from .transitions import TransitionTables

#: Probability of ignoring the greedy rule and moving uniformly at random.
EXPLORATION_PROB: dict[str, float] = {"E0": 1.0, "E1": 0.25, "E2": 0.15}

#: How many recent salvos each enemy model looks at.
MEMORY_LENGTH: dict[str, int] = {"E0": 0, "E1": 1, "E2": 3}


def _normalise_enemy(enemy: str) -> str:
    name = str(enemy).upper()
    if name not in ENEMIES:
        raise ValueError(f"unknown enemy {enemy!r}; choose from {ENEMIES}")
    return name


# Small caches keyed by table identity.  Tables are immutable and cached for
# the lifetime of the process, so a cache hit is always safe.  The returned
# arrays are marked read-only; callers must not modify them.
_UNIFORM_CACHE: dict[tuple[int, int, bool], np.ndarray] = {}
_PROB_CACHE: dict[tuple, np.ndarray] = {}
_PROB_CACHE_LIMIT = 16


def _table_key(tables: TransitionTables) -> tuple[int, int, bool]:
    return (id(tables), tables.n, tables.allow_backward)


def uniform_action_probs(tables: TransitionTables) -> np.ndarray:
    """Uniform distribution over legal actions for every state, shape (S, 4).

    The returned array is cached and read-only.
    """
    key = _table_key(tables)
    cached = _UNIFORM_CACHE.get(key)
    if cached is not None:
        return cached
    legal = tables.valid.T.astype(np.float64)  # (S, 4)
    counts = tables.legal_count.astype(np.float64)
    probs = legal / np.maximum(counts, 1.0)[:, None]
    probs[~tables.valid_state] = 0.0
    probs.setflags(write=False)
    if len(_UNIFORM_CACHE) > 32:
        _UNIFORM_CACHE.clear()
    _UNIFORM_CACHE[key] = probs
    return probs


def salvo_distance_scores(
    tables: TransitionTables,
    salvos: Sequence[Sequence[int]],
    states: np.ndarray | None = None,
) -> np.ndarray:
    """Total Manhattan distance of each state's position to the given salvos.

    For each cell, distance = minimum Manhattan distance to any cell fired at
    in ``salvos``.  A state's score is ``distance(head) + distance(tail)``.
    Optionally restrict the result to the given state indices.
    """
    cell_lists = [np.asarray(s, dtype=np.intp) for s in salvos if len(s) > 0]
    if not cell_lists:
        size = tables.num_states if states is None else len(states)
        return np.zeros(size, dtype=np.int64)
    cells = cell_lists[0] if len(cell_lists) == 1 else np.concatenate(cell_lists)
    # Minimum over the fired-at cells for every board cell (C,).
    dist_cell = tables.dist_matrix[:, cells].min(axis=1)
    head = tables.head_cell if states is None else tables.head_cell[states]
    tail = tables.tail_cell if states is None else tables.tail_cell[states]
    return dist_cell[head] + dist_cell[tail]


def _few_state_probs(
    tables: TransitionTables,
    enemy: str,
    recent: tuple[tuple[int, ...], ...],
    states: np.ndarray,
) -> np.ndarray:
    """Scalar-row evaluation of the enemy rule for a handful of states.

    Used by the environment to evaluate only the ship's current state.  It
    implements exactly the same rule and the same arithmetic as the vectorised
    path below (rows are identical to the corresponding full-table rows) but
    avoids building the (S, 4) arrays for a single lookup.
    """
    n = tables.n
    eps = EXPLORATION_PROB[enemy]
    salvo_rows: list[int] = []
    salvo_cols: list[int] = []
    for salvo in recent:
        for cell in salvo:
            salvo_rows.append(int(cell) // n)
            salvo_cols.append(int(cell) % n)
    actions = tables.possible_actions
    result = np.zeros((len(states), 4), dtype=np.float64)
    for i in range(len(states)):
        state = int(states[i])
        if not tables.valid_state[state]:
            continue
        legal = [a for a in actions if tables.valid[a, state]]
        num_legal = len(legal)
        best_score = -1
        best_actions: list[int] = []
        for action in legal:
            nxt = int(tables.next_state[action, state])
            score = 0
            for cell in (int(tables.head_cell[nxt]), int(tables.tail_cell[nxt])):
                row, col = divmod(cell, n)
                dmin = 1 << 30
                for sr, sc in zip(salvo_rows, salvo_cols):
                    dist = abs(row - sr) + abs(col - sc)
                    if dist < dmin:
                        dmin = dist
                score += dmin
            if score > best_score:
                best_score = score
                best_actions = [action]
            elif score == best_score:
                best_actions.append(action)
        num_best = len(best_actions)
        inv_legal = 1.0 / num_legal
        for action in legal:
            greedy = (1.0 / num_best) if action in best_actions else 0.0
            result[i, action] = (1.0 - eps) * greedy + eps * inv_legal
    return result


def _compute_probs(
    tables: TransitionTables,
    enemy: str,
    recent: tuple[tuple[int, ...], ...],
    states: np.ndarray | None,
) -> np.ndarray:
    """Core of :func:`action_probabilities` for all or a subset of states."""
    uniform = uniform_action_probs(tables)
    uni_rows = uniform if states is None else uniform[states]
    lookback = MEMORY_LENGTH[enemy]
    if lookback == 0 or len(recent) == 0:
        return uni_rows
    if states is not None and len(states) <= 4:
        return _few_state_probs(tables, enemy, recent, states)

    eps = EXPLORATION_PROB[enemy]
    num_states = tables.num_states
    # Score every state (the score of a state is its position's distance to
    # the remembered salvos); each (state, action) then looks up the score of
    # its successor.  A sentinel row with score -1 makes every illegal action
    # strictly worse than any legal one (legal scores are >= 0) without a mask.
    state_score = salvo_distance_scores(tables, recent)  # (S,)
    padded = np.empty(num_states + 1, dtype=state_score.dtype)
    padded[:num_states] = state_score
    padded[num_states] = -1
    next_t = tables.next_state_t if states is None else tables.next_state_t[states]
    action_score = padded[next_t]  # (m, 4)
    best = action_score.max(axis=1, keepdims=True)
    is_best = action_score == best
    num_best = is_best.sum(axis=1, keepdims=True)
    greedy = is_best / num_best  # ties split evenly
    result = (1.0 - eps) * greedy + eps * uni_rows
    # Invalid states have no legal action: zero their rows.
    valid_rows = tables.valid_state if states is None else tables.valid_state[states]
    result *= valid_rows[:, None]
    return result


def action_probabilities(
    tables: TransitionTables,
    enemy: str,
    memory: Sequence[Sequence[int]],
    states: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Compute ``P(action | state)`` for every (or selected) hidden state.

    Parameters
    ----------
    tables:
        Precomputed transition tables of the board.
    enemy:
        ``"E0"``, ``"E1"`` or ``"E2"``.
    memory:
        Salvos the ship has seen, **most recent first**.  Each salvo is a
        sequence of distinct cell indices.  Only the first one (E1) or first
        three (E2) are used.  Empty memory means every level moves randomly.
    states:
        Optional subset of state indices.  The environment uses this to
        evaluate only the ship's current state; the predicted rows are exactly
        the corresponding rows of the full table (same code path).

    Returns
    -------
    numpy.ndarray
        Array of shape ``(num_states, num_actions)`` for the full table, or
        ``(len(states), num_actions)`` for a subset.  Rows of valid states sum
        to 1; rows of invalid states are all zero; illegal actions get
        probability 0.  The full table is cached per memory state and marked
        read-only, so the matched agent and the environment share one
        computation per turn.
    """
    enemy = _normalise_enemy(enemy)
    lookback = MEMORY_LENGTH[enemy]
    recent = tuple(tuple(int(c) for c in s) for s in memory[:lookback])
    key = (_table_key(tables), enemy, recent)
    cached = _PROB_CACHE.get(key)

    if states is not None:
        state_arr = np.asarray(states, dtype=np.intp)
        if cached is not None:
            return cached[state_arr]
        return _compute_probs(tables, enemy, recent, state_arr)

    if cached is not None:
        return cached
    result = _compute_probs(tables, enemy, recent, None)
    if not result.flags.writeable:
        # Already a shared read-only cache entry (uniform table).
        return result
    result.setflags(write=False)
    if len(_PROB_CACHE) >= _PROB_CACHE_LIMIT:
        _PROB_CACHE.clear()
    _PROB_CACHE[key] = result
    return result


def sample_action(probs_row: np.ndarray, rng: np.random.Generator) -> int:
    """Sample one action index from a probability row using one uniform draw."""
    u = float(rng.random())
    cumulative = 0.0
    last_positive = 0
    for idx, value in enumerate(probs_row.tolist()):
        if value <= 0.0:
            continue
        last_positive = idx
        cumulative += value
        if u < cumulative:
            return idx
    # Floating point safety: return the last action with positive mass.
    return last_positive


def propagate_belief(
    belief: np.ndarray,
    probs: np.ndarray,
    tables: TransitionTables,
) -> np.ndarray:
    """Push a belief through an action-probability matrix.

    ``new_belief[s'] = sum_s belief[s] * sum_a probs[s, a] * [next(a, s) = s']``

    Uses ``np.bincount`` per action instead of building a dense ``S x S``
    matrix.  The result is renormalised (it already sums to one when both
    inputs are normalised).
    """
    num_states = tables.num_states
    # One bincount over all legal (state, action) transitions.  Disabled
    # backward moves contribute no entries because src_idx[3] is empty then.
    src = tables.flat_src
    weights = belief[src] * probs[src, tables.flat_action]
    out = np.bincount(tables.flat_dst, weights=weights, minlength=num_states)
    total = float(out.sum())
    if total > 0.0:
        out /= total
    return out


def radar_likelihood(
    tables: TransitionTables, radar_p: float, report: int
) -> np.ndarray:
    """``P(report | state)`` for every hidden state, shape ``(S,)``.

    A Mode-B radar report equals the true head with probability ``radar_p``;
    otherwise it is a uniformly random in-board neighbour of the true head.
    """
    n = tables.n
    like_cell = np.zeros(tables.num_cells, dtype=np.float64)
    like_cell[report] = radar_p
    if radar_p < 1.0:
        neighbours = neighbors_of_cell(n, report)
        for nb in neighbours:
            deg = len(neighbors_of_cell(n, nb))
            like_cell[nb] = (1.0 - radar_p) / deg
    like = like_cell[tables.head_cell]
    return np.where(tables.valid_state, like, 0.0)


def sample_radar_report(
    n: int,
    true_head: int,
    radar_p: float,
    rng: np.random.Generator,
) -> int:
    """Draw a radar report for ``true_head`` (true with prob ``radar_p``)."""
    if rng.random() < radar_p:
        return int(true_head)
    neighbours = neighbors_of_cell(n, int(true_head))
    idx = int(rng.integers(0, len(neighbours)))
    return int(neighbours[idx])


def valid_cells_after_actions(tables: TransitionTables, state: int) -> list[int]:
    """Return the legal action indices from ``state`` (helper for tests/GUI)."""
    return [
        int(a) for a in tables.possible_actions if bool(tables.valid[a, state])
    ]


__all__ = [
    "EXPLORATION_PROB",
    "MEMORY_LENGTH",
    "action_probabilities",
    "propagate_belief",
    "radar_likelihood",
    "salvo_distance_scores",
    "sample_action",
    "sample_radar_report",
    "uniform_action_probs",
    "valid_cells_after_actions",
    "BACKWARD",
]
