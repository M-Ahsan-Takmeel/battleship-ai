"""Phase 1 tests: enemy probability model, belief propagation, radar."""

from __future__ import annotations

import numpy as np
import pytest

from battleship.enemies import (
    EXPLORATION_PROB,
    action_probabilities,
    propagate_belief,
    radar_likelihood,
    sample_action,
    sample_radar_report,
    uniform_action_probs,
)
from battleship.geometry import (
    cell_to_rc,
    neighbors_of_cell,
    reference_next_state,
    reference_state_cells,
)
from battleship.transitions import get_tables


# ---------------------------------------------------------------------------
# Independent slow oracle for the enemy probabilities
# ---------------------------------------------------------------------------
def slow_probs(
    n: int,
    tables,
    enemy: str,
    memory: list[list[int]],
    state: int,
    allow_backward: bool,
) -> np.ndarray:
    """Plain-Python recomputation of P(action | state) for one state."""
    probs = np.zeros(4, dtype=np.float64)
    legal = [
        a
        for a in range(4)
        if reference_next_state(n, state, a, allow_backward) is not None
    ]
    if not legal:
        return probs
    if enemy == "E0" or len(memory) == 0:
        for a in legal:
            probs[a] = 1.0 / len(legal)
        return probs
    lookback = 1 if enemy == "E1" else 3
    cells = sorted({c for salvo in memory[:lookback] for c in salvo})
    eps = EXPLORATION_PROB[enemy]

    def manhattan(a: int, b: int) -> int:
        ra, ca = cell_to_rc(n, a)
        rb, cb = cell_to_rc(n, b)
        return abs(ra - rb) + abs(ca - cb)

    def score(st: int) -> int:
        head, tail = reference_state_cells(n, st)
        return sum(min(manhattan(c, f) for f in cells) for c in (head, tail))

    scores = {
        a: score(reference_next_state(n, state, a, allow_backward)) for a in legal
    }
    best = max(scores.values())
    best_actions = [a for a in legal if scores[a] == best]
    for a in legal:
        probs[a] = eps / len(legal)
        if a in best_actions:
            probs[a] += (1.0 - eps) / len(best_actions)
    return probs


@pytest.mark.parametrize("enemy", ["E0", "E1", "E2"])
@pytest.mark.parametrize("allow_backward", [False, True])
def test_probabilities_match_slow_oracle(enemy: str, allow_backward: bool) -> None:
    n = 5
    tables = get_tables(n, allow_backward)
    rng = np.random.default_rng(123)
    memories = [
        [],
        [[12, 13, 14]],
        [[12, 13, 14], [3, 4, 5]],
        [[1, 2, 3], [20, 21, 22], [7, 8, 9]],
        [[1, 2, 3], [20, 21, 22], [7, 8, 9], [0, 24, 6]],  # 4th salvo ignored
    ]
    for memory in memories:
        probs = action_probabilities(tables, enemy, memory)
        assert probs.shape == (tables.num_states, 4)
        assert (probs >= -1e-15).all()
        row_sums = probs.sum(axis=1)
        assert np.allclose(row_sums[tables.valid_state], 1.0)
        assert (row_sums[~tables.valid_state] == 0.0).all()
        # probabilistic sample of states checked against the slow oracle
        for state in rng.choice(tables.num_states, size=25, replace=False):
            state = int(state)
            expected = slow_probs(n, tables, enemy, memory, state, allow_backward)
            np.testing.assert_allclose(probs[state], expected, atol=1e-12)


@pytest.mark.parametrize("enemy", ["E0", "E1", "E2"])
def test_subset_rows_equal_full_table(enemy: str) -> None:
    """The environment's subset lookup must equal the belief agent's full table."""
    tables = get_tables(6, True)
    rng = np.random.default_rng(5)
    for memory in ([], [[0, 1, 2]], [[0, 1, 2], [5, 6, 7], [10, 11, 12]]):
        full = action_probabilities(tables, enemy, memory)
        states = rng.choice(tables.num_states, size=7, replace=False)
        sub = action_probabilities(tables, enemy, memory, states=states)
        np.testing.assert_allclose(sub, full[states], atol=1e-15)
        single = action_probabilities(tables, enemy, memory, states=[int(states[0])])
        np.testing.assert_allclose(single[0], full[int(states[0])], atol=1e-15)
        invalid_states = np.flatnonzero(~tables.valid_state)[:3]
        sub_invalid = action_probabilities(tables, enemy, memory, states=invalid_states)
        assert (sub_invalid == 0.0).all()


@pytest.mark.parametrize("enemy", ["E0", "E1", "E2"])
def test_probability_rows_sum_to_one(enemy: str) -> None:
    tables = get_tables(7, False)
    memory = [[0, 1, 2], [10, 11, 12], [20, 21, 22]]
    probs = action_probabilities(tables, enemy, memory)
    valid = tables.valid_state
    assert np.allclose(probs[valid].sum(axis=1), 1.0, atol=1e-12)
    assert (probs[valid] >= 0).all()
    assert np.allclose(probs[~valid].sum(axis=1), 0.0)
    # illegal actions have zero probability
    illegal = ~tables.valid.T
    assert (probs[illegal] == 0.0).all()
    # backward column is entirely zero when backward is disabled
    assert (probs[:, 3] == 0.0).all()


@pytest.mark.parametrize("enemy", ["E0", "E1", "E2"])
def test_no_salvo_means_uniform_random(enemy: str) -> None:
    tables = get_tables(6, True)
    probs = action_probabilities(tables, enemy, [])
    uniform = uniform_action_probs(tables)
    np.testing.assert_allclose(probs, uniform)
    valid_rows = tables.valid_state
    counts = tables.legal_count[valid_rows]
    for state in np.flatnonzero(valid_rows)[:20]:
        n_legal = int(tables.legal_count[state])
        assert np.allclose(probs[state, tables.valid[:, state]], 1.0 / n_legal)
        assert n_legal >= 1
    assert (counts >= 1).all()


def test_e0_ignores_salvos() -> None:
    tables = get_tables(6, False)
    p0 = action_probabilities(tables, "E0", [])
    p1 = action_probabilities(tables, "E0", [[0, 1, 2], [5, 6, 7]])
    np.testing.assert_allclose(p0, p1)


@pytest.mark.parametrize("enemy", ["E1", "E2"])
def test_greedy_choice_and_exploration_probabilities(enemy: str) -> None:
    n = 6
    tables = get_tables(n, False)
    salvo = [[0, 1, 2]]
    probs = action_probabilities(tables, enemy, salvo)
    eps = EXPLORATION_PROB[enemy]
    # find a state with a unique farthest action
    found = False
    for state in np.flatnonzero(tables.valid_state):
        n_legal = int(tables.legal_count[state])
        if n_legal < 2:
            continue
        greedy = probs[state]  # includes exploration
        legal_cols = np.flatnonzero(tables.valid[:, state])
        vals = np.sort(greedy[legal_cols])
        # unique best: one value (1-eps)+eps/L, the rest eps/L
        best = (1 - eps) + eps / n_legal
        rest = eps / n_legal
        if np.isclose(vals[-1], best, atol=1e-12) and np.allclose(
            vals[:-1], rest, atol=1e-12
        ):
            found = True
            break
    assert found, "expected at least one state with a unique farthest action"


def test_e2_uses_only_last_three_salvos() -> None:
    tables = get_tables(6, False)
    recent = [[0, 1, 2], [10, 11, 12], [20, 21, 22]]
    m3 = list(recent)
    m4 = recent + [[30, 31, 32]]
    np.testing.assert_allclose(
        action_probabilities(tables, "E2", m3),
        action_probabilities(tables, "E2", m4),
    )
    # E1 only looks at the most recent salvo
    np.testing.assert_allclose(
        action_probabilities(tables, "E1", [recent[0]]),
        action_probabilities(tables, "E1", m3),
    )
    # ... and the order of memory matters (most recent first)
    assert not np.allclose(
        action_probabilities(tables, "E1", [[0, 1, 2], [20, 21, 22]]),
        action_probabilities(tables, "E1", [[20, 21, 22], [0, 1, 2]]),
    )


def test_sampling_follows_probabilities() -> None:
    tables = get_tables(5, False)
    memory = [[0, 1, 2]]
    probs = action_probabilities(tables, "E1", memory)
    rng = np.random.default_rng(42)
    counts = np.zeros(4)
    draws = 4000
    state = int(np.flatnonzero(tables.valid_state & (tables.legal_count == 3))[0])
    for _ in range(draws):
        counts[sample_action(probs[state], rng)] += 1
    empirical = counts / draws
    assert np.allclose(empirical, probs[state], atol=0.03)


def test_propagate_belief_matches_brute_force() -> None:
    tables = get_tables(5, True)
    rng = np.random.default_rng(3)
    belief = rng.random(tables.num_states) * tables.valid_state
    belief /= belief.sum()
    memory = [[4, 5, 6], [10, 11, 12]]
    probs = action_probabilities(tables, "E2", memory)
    got = propagate_belief(belief, probs, tables)
    expected = np.zeros(tables.num_states)
    for s in range(tables.num_states):
        if not tables.valid_state[s] or belief[s] == 0:
            continue
        for a in range(4):
            nxt = int(tables.next_state[a, s])
            if nxt >= 0:
                expected[nxt] += belief[s] * probs[s, a]
    np.testing.assert_allclose(got, expected, atol=1e-12)
    assert abs(got.sum() - 1.0) < 1e-12
    assert (got >= 0).all()


# ---------------------------------------------------------------------------
# Radar
# ---------------------------------------------------------------------------
def test_radar_likelihood_sums_to_one_over_reports() -> None:
    n = 6
    tables = get_tables(n, False)
    p = 0.7
    total = np.zeros(tables.num_states)
    for report in range(n * n):
        total += radar_likelihood(tables, p, report)
    np.testing.assert_allclose(total[tables.valid_state], 1.0, atol=1e-12)
    assert (total[~tables.valid_state] == 0.0).all()


def test_radar_likelihood_values() -> None:
    n = 5
    tables = get_tables(n, False)
    p = 0.7
    report = 2 * n + 2  # centre cell, 4 neighbours
    like = radar_likelihood(tables, p, report)
    for state in np.flatnonzero(tables.valid_state):
        head = int(tables.head_cell[state])
        hr, hc = cell_to_rc(n, head)
        rr, rc = cell_to_rc(n, report)
        if head == report:
            expected = p
        elif abs(hr - rr) + abs(hc - rc) == 1:
            expected = (1 - p) / len(neighbors_of_cell(n, head))
        else:
            expected = 0.0
        assert abs(like[state] - expected) < 1e-12
    # corner report: the true head can be the corner itself or one of its 2 neighbours
    corner = radar_likelihood(tables, p, 0)
    heads = set(int(tables.head_cell[s]) for s in np.flatnonzero(corner > 0))
    assert heads == {0, 1, n}
    # corner neighbour's report probability is (1-p)/deg(head)
    state_at_nb = int(np.flatnonzero(tables.head_cell == n)[0])
    assert abs(corner[state_at_nb] - (1 - p) / 3.0) < 1e-12


def test_radar_sampling_accuracy_and_neighbours() -> None:
    n = 6
    rng = np.random.default_rng(11)
    p = 0.7
    draws = 20000
    correct = 0
    for _ in range(draws):
        true_head = 2 * n + 3
        report = sample_radar_report(n, true_head, p, rng)
        if report == true_head:
            correct += 1
        else:
            assert report in neighbors_of_cell(n, true_head)
    fraction = correct / draws
    assert abs(fraction - p) < 0.02, fraction
    assert 0.67 < fraction < 0.73


def test_expected_enemy_movement_far_from_salvo() -> None:
    """A greedy state should assign most mass to actions moving away."""
    n = 8
    tables = get_tables(n, False)
    # Ship at (4, 4) facing east (tail at (4, 3)); salvos sit to the north and
    # south of it.  Forward (east) is uniquely farthest; both turns head
    # towards one of the fired-at cells.
    memory = [[1 * n + 4, 7 * n + 4, 1 * n + 5]]
    state = (4 * n + 4) * 4 + 1  # head (4,4) facing E
    probs = action_probabilities(tables, "E1", memory)[state]
    assert probs[1] == pytest.approx(probs[2])  # tied (left/right) incl. exploration
    assert probs[0] > probs[1]
    assert probs[0] == pytest.approx(0.75 + 0.25 / 3)
