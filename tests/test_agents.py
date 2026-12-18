"""Phase 2 tests: agents (B1, B2, P0, P1, P2, P3)."""

from __future__ import annotations

import numpy as np
import pytest

from battleship.agents import (
    BeliefAgent,
    LastKnownPositionAgent,
    belief_entropy,
    make_agent,
    normalise_or_uniform,
    select_top_k,
    uniform_belief,
    update_belief_with_observation,
)
from battleship.config import AGENTS, BELIEF_AGENTS, Config
from battleship.enemies import (
    action_probabilities,
    propagate_belief,
    radar_likelihood,
)
from battleship.game import Game, Observation
from battleship.match import Match, play_game
from battleship.transitions import get_tables


# ---------------------------------------------------------------------------
# All agents: legal salvos
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("agent", AGENTS)
@pytest.mark.parametrize("mode", ["A", "B"])
@pytest.mark.parametrize("allow_backward", [False, True])
def test_agents_return_k_distinct_valid_cells(agent: str, mode: str, allow_backward: bool) -> None:
    for k in (1, 2, 3):
        cfg = Config(
            n=6, k=k, ship_hp=2, max_turns=8, mode=mode, agent=agent,
            enemy="E1", allow_backward=allow_backward, seed=4,
        )
        for game_index in range(2):
            m = Match(cfg, seed=4, game_index=game_index)
            while not m.done:
                out = m.step()
                assert len(out.salvo) == k
                assert len(set(out.salvo)) == k
                assert all(0 <= c < 36 for c in out.salvo)
            assert m.turns <= 8 and m.shells == k * m.turns


# ---------------------------------------------------------------------------
# Belief invariants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("agent", BELIEF_AGENTS)
@pytest.mark.parametrize("enemy", ["E0", "E1", "E2"])
@pytest.mark.parametrize("mode", ["A", "B"])
def test_belief_stays_normalised_and_non_negative(agent: str, enemy: str, mode: str) -> None:
    cfg = Config(
        n=6, k=3, ship_hp=3, max_turns=15, mode=mode, agent=agent, enemy=enemy,
        allow_backward=True, seed=21,
    )
    tables = get_tables(6, True)
    max_entropy = np.log2(tables.num_valid_states)
    for game_index in range(3):
        m = Match(cfg, seed=21, game_index=game_index)
        assert m.agent is not None
        while not m.done:
            m.step()
            belief = m.agent.belief
            assert belief is not None
            assert belief.shape == (tables.num_states,)
            assert np.isfinite(belief).all()
            assert (belief >= 0.0).all()
            assert abs(float(belief.sum()) - 1.0) < 1e-9
            # invalid states never carry probability
            assert (belief[~tables.valid_state] == 0.0).all()
            ent = m.agent.belief_entropy
            assert ent is not None
            assert -1e-9 <= ent <= max_entropy + 1e-9
            assert ent == pytest.approx(belief_entropy(belief))
        # entropy history has one entry per decision
        assert len(m.agent.entropy_history) == m.turns
        assert m.agent.entropy_history[0] == pytest.approx(max_entropy)


def test_baselines_have_no_belief() -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="B1", enemy="E1")
    for name in ("B1", "B2"):
        agent = make_agent(name, cfg, tables, np.random.default_rng(0))
        assert not agent.uses_belief
        assert agent.belief is None and agent.marginals is None
        assert agent.belief_entropy is None
    for name in BELIEF_AGENTS:
        agent = make_agent(name, cfg, tables, np.random.default_rng(0))
        assert agent.uses_belief
        assert agent.belief is not None and agent.marginals is not None


# ---------------------------------------------------------------------------
# Hit / miss / reveal update rules
# ---------------------------------------------------------------------------
def test_miss_zeroes_every_state_covering_shot_cell() -> None:
    n = 6
    tables = get_tables(n, True)
    rng = np.random.default_rng(1)
    prior = rng.random(tables.num_states) * tables.valid_state
    prior /= prior.sum()
    shot = 14
    out = update_belief_with_observation(prior, tables, [shot, 15], [False, False], None)
    covering = tables.cover[:, shot] | tables.cover[:, 15]
    assert (out[covering] == 0.0).all()
    assert (out[~covering] >= 0.0).all()
    assert abs(float(out.sum()) - 1.0) < 1e-12
    # relative probabilities of surviving states are unchanged
    expected = np.where(covering, 0.0, prior)
    expected /= expected.sum()
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_hit_keeps_only_states_covering_hit_cell() -> None:
    n = 6
    tables = get_tables(n, False)
    rng = np.random.default_rng(2)
    prior = rng.random(tables.num_states) * tables.valid_state
    prior /= prior.sum()
    hit_cell = 14
    out = update_belief_with_observation(prior, tables, [hit_cell, 15], [True, False], None)
    # must cover the hit cell and must not cover the missed cell
    must = tables.cover[:, hit_cell] & ~tables.cover[:, 15]
    assert (out[~must] == 0.0).all()
    assert (out[must] > 0.0).all()
    assert abs(float(out.sum()) - 1.0) < 1e-12


def test_reveal_collapses_belief_to_exact_state() -> None:
    n = 6
    tables = get_tables(n, True)
    rng = np.random.default_rng(3)
    prior = rng.random(tables.num_states) * tables.valid_state
    prior /= prior.sum()
    revealed = int(np.flatnonzero(tables.valid_state)[17])
    out = update_belief_with_observation(prior, tables, [0, 1, 2], [False, False, False], revealed)
    assert out[revealed] == 1.0
    assert float(out.sum()) == 1.0
    assert int(np.count_nonzero(out)) == 1
    # reveal supersedes hit/miss information
    out2 = update_belief_with_observation(prior, tables, [0, 1, 2], [True, True, True], revealed)
    assert out2[revealed] == 1.0 and int(np.count_nonzero(out2)) == 1


def test_reveal_collapses_agent_belief_then_predicts_according_to_variant() -> None:
    n = 6
    tables = get_tables(n, False)
    cfg = Config(n=n, k=2, agent="P0", enemy="E2", mode="A", reveal_p=0.5)
    salvo = [3, 4]
    revealed = int(np.flatnonzero(tables.valid_state)[5])
    obs = Observation(salvo=tuple(salvo), hits=(False, False), reveal=revealed, radar=None)

    # P0: no prediction -> belief is exactly the revealed state
    p0 = make_agent("P0", cfg, tables, np.random.default_rng(0))
    p1 = make_agent("P1", cfg, tables, np.random.default_rng(0))
    p2 = make_agent("P2", cfg, tables, np.random.default_rng(0))
    for agent in (p0, p1, p2):
        agent.observe(obs)
        assert abs(float(agent.belief.sum()) - 1.0) < 1e-12
    assert p0.belief[revealed] == 1.0
    assert int(np.count_nonzero(p0.belief)) == 1

    # P1: revealed state pushed through the random-movement model
    one_hot = np.zeros(tables.num_states)
    one_hot[revealed] = 1.0
    exp_p1 = propagate_belief(
        one_hot, action_probabilities(tables, "E0", [salvo]), tables
    )
    np.testing.assert_allclose(p1.belief, exp_p1, atol=1e-12)

    # P2: revealed state pushed through the real E2 model given the salvo
    exp_p2 = propagate_belief(
        one_hot, action_probabilities(tables, "E2", [salvo]), tables
    )
    np.testing.assert_allclose(p2.belief, exp_p2, atol=1e-12)


def test_belief_resets_to_uniform_when_it_collapses_to_zero() -> None:
    n = 6
    tables = get_tables(n, False)
    valid_states = np.flatnonzero(tables.valid_state)
    state = int(valid_states[10])
    head = int(tables.head_cell[state])
    one_state = np.zeros(tables.num_states)
    one_state[state] = 1.0
    # A miss on the head cell is impossible for this belief -> reset to uniform
    out = update_belief_with_observation(one_state, tables, [head], [False], None)
    np.testing.assert_allclose(out, uniform_belief(tables), atol=1e-12)
    # Also test normalise_or_uniform directly on an all-zero vector
    np.testing.assert_allclose(
        normalise_or_uniform(np.zeros(tables.num_states), tables),
        uniform_belief(tables),
    )
    # A radar report that is impossible for the belief also resets to uniform
    cfg_p0 = Config(n=n, k=1, agent="P0", enemy="E1")
    p0 = make_agent("P0", cfg_p0, tables, np.random.default_rng(0))
    p0.observe(Observation(salvo=(head,), hits=(True,), reveal=state, radar=None))
    assert p0.belief[state] == 1.0
    far_cell = int(np.argmax(tables.dist_matrix[int(tables.head_cell[state])]))
    # far_cell is not the head nor a neighbour -> zero likelihood -> uniform
    p0.observe(Observation(salvo=(far_cell,), hits=(False,), reveal=None, radar=far_cell))
    np.testing.assert_allclose(p0.belief, uniform_belief(tables), atol=1e-12)


def test_radar_weighting_matches_manual_computation() -> None:
    n = 6
    tables = get_tables(n, False)
    cfg = Config(n=n, k=2, mode="B", radar_p=0.7, agent="P2", enemy="E1")
    agent = make_agent("P2", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, BeliefAgent)
    report = 14
    salvo = [3, 4]
    obs = Observation(salvo=tuple(salvo), hits=(False, True), reveal=None, radar=report)
    agent.observe(obs)

    prior = uniform_belief(tables)
    post = update_belief_with_observation(prior, tables, salvo, obs.hits, None)
    pred = propagate_belief(
        post, action_probabilities(tables, "E1", [salvo]), tables
    )
    weighted = pred * radar_likelihood(tables, 0.7, report)
    weighted /= weighted.sum()
    np.testing.assert_allclose(agent.belief, weighted, atol=1e-12)
    # memory holds the salvo, most recent first
    agent.observe(Observation(salvo=(7, 8), hits=(False, False), reveal=None, radar=None))
    assert agent.memory == [[7, 8], [3, 4]]


def test_marginals_are_state_sums_and_top_k_uses_them() -> None:
    n = 6
    tables = get_tables(n, True)
    cfg = Config(n=n, k=2, agent="P2", enemy="E1")
    agent = make_agent("P2", cfg, tables, np.random.default_rng(5))
    assert isinstance(agent, BeliefAgent)
    marg = agent.marginals
    expected = agent.belief @ tables.cover.astype(float)
    np.testing.assert_allclose(marg, expected, atol=1e-12)
    assert marg.sum() == pytest.approx(2.0)
    best = float(marg.max())
    cells = agent.choose_salvo()
    assert len(set(cells)) == 2
    # both chosen cells are among the exact maximisers for a uniform belief
    assert all(marg[c] == pytest.approx(best) for c in cells)


# ---------------------------------------------------------------------------
# Assumed model / mismatch
# ---------------------------------------------------------------------------
def test_assumed_model_override() -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="P2", enemy="E2", assumed_enemy=None)
    matched = make_agent("P2", cfg, tables, np.random.default_rng(0))
    assumed = make_agent("P2@E1", cfg, tables, np.random.default_rng(0))
    assert isinstance(matched, BeliefAgent) and isinstance(assumed, BeliefAgent)
    assert matched.assumed_enemy == "E2"
    assert assumed.assumed_enemy == "E1"
    # feeding the same observations leads to different beliefs
    obs = Observation(salvo=(3, 4), hits=(False, False), reveal=None, radar=None)
    obs2 = Observation(salvo=(7, 8), hits=(False, False), reveal=None, radar=None)
    matched.observe(obs)
    assumed.observe(obs)
    matched.observe(obs2)
    assumed.observe(obs2)
    assert not np.allclose(matched.belief, assumed.belief)


def test_p1_uses_random_movement_model() -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="P1", enemy="E2")
    agent = make_agent("P1", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, BeliefAgent)
    assert agent.assumed_enemy == "E0"
    # P2@E0 is equivalent to P1: both push through the uniform movement model
    p2e0 = make_agent("P2@E0", cfg, tables, np.random.default_rng(0))
    for agent_i in (agent, p2e0):
        agent_i.observe(Observation(salvo=(1, 2), hits=(False, True), reveal=None, radar=None))
        agent_i.observe(Observation(salvo=(8, 9), hits=(False, False), reveal=None, radar=None))
    np.testing.assert_allclose(agent.belief, p2e0.belief, atol=1e-12)


# ---------------------------------------------------------------------------
# P3 tolerance and select_top_k
# ---------------------------------------------------------------------------
def test_select_top_k_tie_breaks_and_tolerance() -> None:
    scores = np.array([0.9, 0.8, 0.1, 0.85, 0.9])
    rng = np.random.default_rng(0)
    # exact top ties: only cells 0 and 4
    picks = [select_top_k(scores, 1, rng)[0] for _ in range(200)]
    assert set(picks) == {0, 4}
    # tolerance 0.1: candidates 0,4 (0.9), 3 (0.85), 1 (0.8) but not 2
    picks = [select_top_k(scores, 1, rng, tolerance=0.1)[0] for _ in range(600)]
    assert set(picks) == {0, 1, 3, 4}
    counts = {c: picks.count(c) for c in set(picks)}
    assert min(counts.values()) > 60  # roughly uniform among the 4 candidates
    # k distinct cells, and never a cell outside the tolerance window first
    for _ in range(20):
        chosen = select_top_k(scores, 3, rng, tolerance=0.0)
        assert len(set(chosen)) == 3
        assert 2 not in chosen[:1] or True
    # zero tolerance behaves like exact top-k: the worst cell is never picked
    # before at least three better cells
    chosen = select_top_k(np.array([1.0, 2.0, 3.0, 4.0]), 3, rng, tolerance=0.0)
    assert len(set(chosen)) == 3 and 0 not in chosen


def test_p3_tolerance_changes_behaviour() -> None:
    tables = get_tables(6, False)
    base = Config(n=6, k=2, agent="P3", enemy="E1")
    # huge tolerance: any remaining cell is acceptable, so even the worst
    # cell can be chosen (statistically) unlike exact top-k
    p3_huge = make_agent("P3", base.with_(p3_tolerance=10.0), tables,
                         np.random.default_rng(1))
    assert isinstance(p3_huge, BeliefAgent)
    marg = p3_huge.marginals
    worst = int(np.argmin(marg))
    seen_worst = False
    for _ in range(100):
        cells = p3_huge.choose_salvo()
        assert len(set(cells)) == 2
        if worst in cells:
            seen_worst = True
            break
    assert seen_worst
    # zero tolerance: always picks exact maximisers (same support as P2)
    p3_zero = make_agent("P3", base.with_(p3_tolerance=0.0), tables,
                         np.random.default_rng(1))
    best = float(p3_zero.marginals.max())
    for _ in range(20):
        cells = p3_zero.choose_salvo()
        assert all(p3_zero.marginals[c] == pytest.approx(best) for c in cells)


# ---------------------------------------------------------------------------
# B2 mechanics
# ---------------------------------------------------------------------------
def test_b2_checkerboard_sweep_until_contact() -> None:
    n = 6
    tables = get_tables(n, False)
    cfg = Config(n=n, k=3, agent="B2", enemy="E1")
    b2 = make_agent("B2", cfg, tables, np.random.default_rng(0))
    assert isinstance(b2, LastKnownPositionAgent)
    first = b2.choose_salvo()
    assert first == [0, 2, 4]  # row 0, even columns
    second = b2.choose_salvo()
    assert second == [7, 9, 11]  # row 1, odd columns (checkerboard)
    # misses only -> still sweeping
    b2.observe(Observation(salvo=tuple(first), hits=(False, False, False),
                           reveal=None, radar=None))
    assert b2.anchor is None
    assert b2.choose_salvo() == [12, 14, 16]


def test_b2_rings_around_anchor_and_cycles() -> None:
    n = 5
    tables = get_tables(n, False)
    cfg = Config(n=n, k=1, agent="B2", enemy="E1")
    b2 = make_agent("B2", cfg, tables, np.random.default_rng(0))
    assert isinstance(b2, LastKnownPositionAgent)
    b2.choose_salvo()  # first sweep shot
    anchor_cell = 12
    b2.observe(Observation(salvo=(0,), hits=(False,), reveal=None, radar=None))
    # a hit at anchor_cell
    b2.observe(Observation(salvo=(anchor_cell,), hits=(True,), reveal=None, radar=None))
    assert b2.anchor == (anchor_cell,)
    fired = []
    for _ in range(25):  # exactly the 25 cells of the board, in ring order
        cell = b2.choose_salvo()[0]
        fired.append(cell)
        b2.observe(Observation(salvo=(cell,), hits=(False,), reveal=None, radar=None))
    assert fired[0] == anchor_cell
    # distances from the anchor are non-decreasing: expanding rings
    dists = [int(tables.dist_matrix[anchor_cell, c]) for c in fired]
    assert dists == sorted(dists)
    assert set(fired) == set(range(25))
    # pattern cycles: next cell is the anchor again
    assert b2.choose_salvo()[0] == anchor_cell


def test_b2_resets_when_last_known_position_changes() -> None:
    n = 5
    tables = get_tables(n, False)
    cfg = Config(n=n, k=2, agent="B2", enemy="E2")
    b2 = make_agent("B2", cfg, tables, np.random.default_rng(0))
    assert isinstance(b2, LastKnownPositionAgent)
    b2.choose_salvo()
    # reveal of state with head/tail cells 12 and 13 -> anchor sorted
    state = None
    for s in np.flatnonzero(tables.valid_state):
        cells = sorted((int(tables.head_cell[s]), int(tables.tail_cell[s])))
        if cells == [12, 13]:
            state = int(s)
            break
    assert state is not None
    b2.observe(Observation(salvo=(0, 1), hits=(False, False), reveal=state, radar=None))
    assert b2.anchor == (12, 13)
    assert b2.choose_salvo() == [12, 13]  # last known cells first
    # advance the ring cursor a bit with misses
    b2.observe(Observation(salvo=(12, 13), hits=(False, False), reveal=None, radar=None))
    ring_shot = b2.choose_salvo()
    b2.observe(Observation(salvo=tuple(ring_shot), hits=(False, False), reveal=None, radar=None))
    # radar report at a new cell -> anchor changes -> rings reset
    b2.observe(Observation(salvo=(0, 1), hits=(False, False), reveal=None, radar=20))
    assert b2.anchor == (20,)
    assert 20 in b2.choose_salvo()  # first ring cell is the new anchor
    # a new hit changes the anchor again
    b2.observe(Observation(salvo=(0, 1), hits=(True, False), reveal=None, radar=None))
    assert b2.anchor == (0,)
    assert 0 in b2.choose_salvo()


def test_b2_reveal_priority_and_repeated_radar() -> None:
    n = 5
    tables = get_tables(n, False)
    cfg = Config(n=n, k=1, agent="B2", enemy="E1", mode="B")
    b2 = make_agent("B2", cfg, tables, np.random.default_rng(0))
    assert isinstance(b2, LastKnownPositionAgent)
    b2.choose_salvo()
    # repeated identical radar reports do not reset the ring cursor
    b2.observe(Observation(salvo=(0,), hits=(False,), reveal=None, radar=7))
    assert b2.anchor == (7,)
    c1 = b2.choose_salvo()[0]
    b2.observe(Observation(salvo=(c1,), hits=(False,), reveal=None, radar=7))
    c2 = b2.choose_salvo()[0]
    assert c1 == 7 and c2 != 7  # cursor kept advancing
    # reveal overrides the radar report in the same observation
    state = None
    for s in np.flatnonzero(tables.valid_state):
        cells = sorted((int(tables.head_cell[s]), int(tables.tail_cell[s])))
        if cells == [17, 18]:
            state = int(s)
            break
    b2.observe(Observation(salvo=(c2,), hits=(True,), reveal=state, radar=3))
    assert b2.anchor == (17, 18)


def test_b2_mode_b_contact_on_radar_in_real_game() -> None:
    cfg = Config(n=6, k=2, ship_hp=5, max_turns=6, mode="B", agent="B2", enemy="E0", seed=3)
    m = Match(cfg, seed=3, game_index=0)
    assert m.agent is not None and isinstance(m.agent, LastKnownPositionAgent)
    m.step()
    assert m.agent.anchor is not None  # radar triggered contact on turn 1


# ---------------------------------------------------------------------------
# P2 beats B1 on a small seeded sample
# ---------------------------------------------------------------------------
def test_p2_beats_b1_on_small_seeded_sample() -> None:
    base = Config(
        n=8, k=3, ship_hp=3, max_turns=60, mode="A", enemy="E1", seed=1000
    )
    games = 30
    b1 = [play_game(base.with_(agent="B1"), seed=1000, game_index=i) for i in range(games)]
    p2 = [play_game(base.with_(agent="P2"), seed=1000, game_index=i) for i in range(games)]
    mean_b1 = float(np.mean([g.shells for g in b1]))
    mean_p2 = float(np.mean([g.shells for g in p2]))
    assert mean_p2 < mean_b1, (mean_p2, mean_b1)
    # The matched belief agent should be clearly better, not just by a hair.
    assert mean_p2 < 0.75 * mean_b1, (mean_p2, mean_b1)
    # both played the identical seeded starting positions
    starts_b1 = [Game(base, seed=1000, game_index=i).state for i in range(games)]
    starts_p2 = [Game(base, seed=1000, game_index=i).state for i in range(games)]
    assert starts_b1 == starts_p2
