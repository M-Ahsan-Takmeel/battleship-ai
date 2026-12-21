"""Tests for the nine syllabus-aligned agents and their core algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from battleship.agent_base import (
    belief_entropy,
    cell_marginals,
    normalise_or_uniform,
    top_k_cells,
    uniform_belief,
    update_belief_with_observation,
)
from battleship.agents import (
    BayesFilterAgent,
    CSPAgent,
    GAAgent,
    GameTheoryAgent,
    HMMForwardAgent,
    LPAgent,
    LogicAgent,
    QLearningAgent,
    SearchAgent,
    make_agent,
    parse_agent_spec,
)
from battleship.config import AGENTS, AGENT_METHODS, BELIEF_AGENTS, Config
from battleship.csp_agent import _neighbours as csp_neighbours
from battleship.enemies import (
    action_probabilities,
    propagate_belief,
    radar_likelihood,
)
from battleship.ga_agent import (
    DEFAULT_GENOME,
    crossover,
    feature_matrix,
    heuristic_scores,
    load_genome,
    mutate,
    normalise_genome,
    save_genome,
)
from battleship.game import Game, Observation
from battleship.logic_agent import dpll_sat
from battleship.match import Match
from battleship.qlearning_agent import TACTICS
from battleship.search_agent import manhattan, neighbours, search_order
from battleship.simplex import simplex_max, solve_zero_sum_game
from battleship.transitions import get_tables


# ---------------------------------------------------------------------------
# Roster and factory
# ---------------------------------------------------------------------------
def test_roster_has_exactly_nine_agents_and_parse_spec() -> None:
    assert AGENTS == (
        "SEARCH", "GAME", "LP", "BAYES", "HMM", "QL", "CSP", "LOGIC", "GA",
    )
    assert parse_agent_spec("hmm@e1") == ("HMM", "E1")
    assert parse_agent_spec("HMM") == ("HMM", None)
    with pytest.raises(ValueError):
        parse_agent_spec("NOPE")
    with pytest.raises(ValueError):
        parse_agent_spec("HMM@E9")


@pytest.mark.parametrize(
    "agent,cls",
    [
        ("SEARCH", SearchAgent),
        ("GAME", GameTheoryAgent),
        ("LP", LPAgent),
        ("BAYES", BayesFilterAgent),
        ("HMM", HMMForwardAgent),
        ("QL", QLearningAgent),
        ("CSP", CSPAgent),
        ("LOGIC", LogicAgent),
        ("GA", GAAgent),
    ],
)
def test_factory_returns_expected_agent_class(agent: str, cls: type) -> None:
    cfg = Config(n=6, k=2, agent=agent, enemy="E1")
    tables = get_tables(6, False)
    instance = make_agent(agent, cfg, tables, np.random.default_rng(0))
    assert isinstance(instance, cls)
    assert instance.status_text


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


@pytest.mark.parametrize(
    "agent,methods",
    [("SEARCH", AGENT_METHODS["SEARCH"]), ("GAME", AGENT_METHODS["GAME"])],
)
def test_selectable_algorithm_methods_all_run(agent: str, methods: tuple[str, ...]) -> None:
    tables = get_tables(6, False)
    for method in methods:
        cfg = Config(n=6, k=2, agent=agent, enemy="E1", agent_method=method)
        instance = make_agent(agent, cfg, tables, np.random.default_rng(3))
        for _ in range(4):
            salvo = instance.choose_salvo()
            assert len(salvo) == 2 and len(set(salvo)) == 2
            instance.observe(
                Observation(
                    salvo=tuple(salvo),
                    hits=(False, False),
                    reveal=None,
                    radar=None,
                )
            )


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


def test_uses_belief_flag_only_for_bayes_and_hmm() -> None:
    tables = get_tables(6, False)
    for name in AGENTS:
        cfg = Config(n=6, k=2, agent=name, enemy="E1")
        agent = make_agent(name, cfg, tables, np.random.default_rng(0))
        if name in BELIEF_AGENTS:
            assert agent.uses_belief is True
            assert agent.belief is not None and agent.marginals is not None
            assert agent.belief_entropy is not None
        else:
            assert agent.uses_belief is False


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


def test_reveal_bayes_stays_exact_hmm_predicts_motion() -> None:
    n = 6
    tables = get_tables(n, False)
    cfg = Config(n=n, k=2, agent="HMM", enemy="E2", mode="A", reveal_p=0.5)
    salvo = [3, 4]
    revealed = int(np.flatnonzero(tables.valid_state)[5])
    obs = Observation(salvo=tuple(salvo), hits=(False, False), reveal=revealed, radar=None)

    bayes = make_agent("BAYES", cfg.with_(agent="BAYES"), tables, np.random.default_rng(0))
    hmm = make_agent("HMM", cfg, tables, np.random.default_rng(0))
    for agent in (bayes, hmm):
        agent.observe(obs)
        assert abs(float(agent.belief.sum()) - 1.0) < 1e-12
    # BAYES has no prediction step: exactly the revealed state.
    assert bayes.belief[revealed] == 1.0
    assert int(np.count_nonzero(bayes.belief)) == 1

    # HMM pushes the revealed state through the E2 movement model.
    one_hot = np.zeros(tables.num_states)
    one_hot[revealed] = 1.0
    expected = propagate_belief(
        one_hot, action_probabilities(tables, "E2", [salvo]), tables
    )
    np.testing.assert_allclose(hmm.belief, expected, atol=1e-12)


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
    cfg = Config(n=n, k=1, agent="HMM", enemy="E1")
    hmm = make_agent("HMM", cfg, tables, np.random.default_rng(0))
    hmm.observe(Observation(salvo=(head,), hits=(True,), reveal=state, radar=None))
    far_cell = int(np.argmax(tables.dist_matrix[int(tables.head_cell[state])]))
    # After HMM prediction the impossible radar still has zero support -> uniform
    hmm.observe(Observation(salvo=(far_cell,), hits=(False,), reveal=None, radar=far_cell))
    assert abs(float(hmm.belief.sum()) - 1.0) < 1e-12
    assert np.isfinite(hmm.belief).all()
    assert (hmm.belief >= 0.0).all()


def test_hmm_radar_weighting_matches_manual_computation() -> None:
    n = 6
    tables = get_tables(n, False)
    cfg = Config(n=n, k=2, mode="B", radar_p=0.7, agent="HMM", enemy="E1")
    agent = make_agent("HMM", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, HMMForwardAgent)
    report = 14
    salvo = [3, 4]
    obs = Observation(salvo=tuple(salvo), hits=(False, True), reveal=None, radar=report)
    agent.observe(obs)

    prior = uniform_belief(tables)
    post = update_belief_with_observation(prior, tables, salvo, obs.hits, None)
    pred = propagate_belief(post, action_probabilities(tables, "E1", [salvo]), tables)
    weighted = pred * radar_likelihood(tables, 0.7, report)
    weighted /= weighted.sum()
    np.testing.assert_allclose(agent.belief, weighted, atol=1e-12)
    # memory holds the salvo, most recent first
    agent.observe(Observation(salvo=(7, 8), hits=(False, False), reveal=None, radar=None))
    assert agent.memory == [[7, 8], [3, 4]]


@pytest.mark.parametrize("agent_name", ["BAYES", "HMM"])
def test_marginals_are_state_sums_and_top_k_uses_them(agent_name: str) -> None:
    n = 6
    tables = get_tables(n, True)
    cfg = Config(n=n, k=2, agent=agent_name, enemy="E1")
    agent = make_agent(agent_name, cfg, tables, np.random.default_rng(5))
    marg = agent.marginals
    expected = agent.belief @ tables.cover.astype(float)
    np.testing.assert_allclose(marg, expected, atol=1e-12)
    assert marg.sum() == pytest.approx(2.0)
    best = float(marg.max())
    cells = agent.choose_salvo()
    assert len(set(cells)) == 2
    assert all(marg[c] == pytest.approx(best) for c in cells)


# ---------------------------------------------------------------------------
# Assumed model / mismatch
# ---------------------------------------------------------------------------
def test_hmm_assumed_model_override() -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="HMM", enemy="E2", assumed_enemy=None)
    matched = make_agent("HMM", cfg, tables, np.random.default_rng(0))
    assumed = make_agent("HMM@E1", cfg, tables, np.random.default_rng(0))
    assert isinstance(matched, HMMForwardAgent) and isinstance(assumed, HMMForwardAgent)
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


def test_hmm_factory_assumed_model_matches_config() -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="HMM", enemy="E2", assumed_enemy="E0")
    agent = make_agent("HMM", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, HMMForwardAgent)
    assert agent.assumed_enemy == "E0"


# ---------------------------------------------------------------------------
# top_k_cells helper
# ---------------------------------------------------------------------------
def test_top_k_cells_breaks_ties_and_returns_distinct_cells() -> None:
    scores = np.array([0.9, 0.8, 0.1, 0.85, 0.9])
    rng = np.random.default_rng(0)
    picks = [top_k_cells(scores, 1, rng)[0] for _ in range(200)]
    assert set(picks) == {0, 4}
    chosen = top_k_cells(np.array([1.0, 2.0, 3.0, 4.0]), 3, rng)
    assert len(set(chosen)) == 3 and 0 not in chosen
    # A single cell can never be picked twice even when k > board size.
    assert top_k_cells(np.array([1.0, 2.0]), 5, rng) == [1, 0]


# ---------------------------------------------------------------------------
# SEARCH
# ---------------------------------------------------------------------------
def test_search_helpers_and_strategies() -> None:
    assert neighbours(4, 0) == [1, 4]
    assert neighbours(4, 5) == [1, 4, 6, 9]
    assert manhattan(4, 0, 15) == 6
    for strategy in ("bfs", "dfs", "ucs", "astar"):
        order = search_order(4, 0, strategy, goal=15)
        assert len(order) == 16 and set(order) == set(range(16))
        assert order[0] == 0
    # A* is guided by the Manhattan heuristic toward the goal.
    bfs = search_order(5, 0, "bfs", goal=4)
    astar = search_order(5, 0, "astar", goal=4)
    assert astar.index(4) < bfs.index(4)
    assert search_order(4, 0, "astar", goal=None)[0] == 0


def test_search_agent_uses_contact_as_goal_and_never_repeats() -> None:
    tables = get_tables(5, False)
    cfg = Config(n=5, k=2, agent="SEARCH", enemy="E1")
    agent = make_agent("SEARCH", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, SearchAgent)
    first = agent.choose_salvo()
    assert len(set(first)) == 2
    agent.observe(Observation(salvo=tuple(first), hits=(False, False), reveal=None, radar=None))
    second = agent.choose_salvo()
    assert not set(first) & set(second)
    # A hit sets the anchor and restarts the search from the cursor.
    agent.observe(Observation(salvo=tuple(second), hits=(True, False), reveal=None, radar=None))
    assert agent.anchor == (second[0],)


# ---------------------------------------------------------------------------
# GAME
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["minimax", "expectiminimax", "alphabeta"])
def test_game_theory_methods_choose_valid_salvos(method: str) -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="GAME", enemy="E1", agent_method=method)
    agent = make_agent("GAME", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, GameTheoryAgent)
    salvo = agent.choose_salvo()
    assert len(set(salvo)) == 2
    assert agent.last_value >= 0.0
    agent.observe(Observation(salvo=tuple(salvo), hits=(False, False), reveal=None, radar=None))
    assert agent.memory == [salvo]


def test_game_theory_alphabeta_prunes_and_belief_updates() -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="GAME", enemy="E1", agent_method="alphabeta")
    agent = make_agent("GAME", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, GameTheoryAgent)
    agent.choose_salvo()
    assert agent.pruned >= 0
    before = agent.belief.copy()
    agent.observe(Observation(salvo=(10, 11), hits=(True, False), reveal=None, radar=None))
    assert not np.allclose(before, agent.belief)
    assert abs(float(agent.belief.sum()) - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# LP / simplex
# ---------------------------------------------------------------------------
def test_simplex_max_solves_textbook_lp() -> None:
    # max 3x + 5y  s.t.  x<=4, 2y<=12, 3x+2y<=18, x,y>=0
    x, value = simplex_max(
        A=[[1, 0], [0, 2], [3, 2]],
        b=[4, 12, 18],
        c=[3, 5],
    )
    assert value == pytest.approx(36.0)
    np.testing.assert_allclose(x, [2.0, 6.0], atol=1e-8)


def test_zero_sum_game_returns_mixed_strategy_and_value() -> None:
    strategy, value = solve_zero_sum_game([[1, -1], [-1, 1]])
    np.testing.assert_allclose(strategy, [0.5, 0.5], atol=1e-8)
    assert value == pytest.approx(0.0, abs=1e-8)
    strategy, value = solve_zero_sum_game([[1, 0], [0, 1]])
    np.testing.assert_allclose(strategy, [0.5, 0.5], atol=1e-8)
    assert value == pytest.approx(0.5, abs=1e-8)
    strategy, value = solve_zero_sum_game(
        [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
    )
    np.testing.assert_allclose(strategy, [1 / 3, 1 / 3, 1 / 3], atol=1e-6)
    assert value == pytest.approx(0.0, abs=1e-6)


def test_lp_agent_uses_mixed_strategy_and_updates_belief() -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="LP", enemy="E1")
    agent = make_agent("LP", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, LPAgent)
    salvo = agent.choose_salvo()
    assert len(set(salvo)) == 2
    assert len(agent.last_strategy) > 0
    assert sum(agent.last_strategy) == pytest.approx(1.0)
    agent.observe(Observation(salvo=tuple(salvo), hits=(False, False), reveal=None, radar=None))
    assert abs(float(agent.belief.sum()) - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Q-Learning
# ---------------------------------------------------------------------------
def test_qlearning_updates_q_values_and_uses_tactics() -> None:
    tables = get_tables(6, False)
    cfg = Config(n=6, k=2, agent="QL", enemy="E1")
    agent = make_agent("QL", cfg, tables, np.random.default_rng(1))
    assert isinstance(agent, QLearningAgent)
    salvo = agent.choose_salvo()
    assert len(set(salvo)) == 2
    assert agent.last_action in range(len(TACTICS))
    before_state = agent.prev_state
    before_action = agent.prev_action
    old_value = agent.q[before_state][before_action]
    agent.observe(Observation(salvo=tuple(salvo), hits=(True, False), reveal=None, radar=None))
    assert agent.last_hit == 1 and agent.turns_since_hit == 0
    assert agent.q[before_state][before_action] != old_value
    assert agent.epsilon <= 0.10
    # A miss increments turns since hit and applies a negative reward.
    salvo2 = agent.choose_salvo()
    agent.observe(Observation(salvo=tuple(salvo2), hits=(False, False), reveal=None, radar=None))
    assert agent.last_hit == 0 and agent.turns_since_hit == 1


# ---------------------------------------------------------------------------
# CSP
# ---------------------------------------------------------------------------
def test_csp_helpers_and_constraints() -> None:
    assert csp_neighbours(4, 0) == [1, 4]
    assert csp_neighbours(4, 15) == [11, 14]
    tables = get_tables(4, False)
    cfg = Config(n=4, k=2, agent="CSP", enemy="E1")
    agent = make_agent("CSP", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, CSPAgent)
    # Hit at 0, miss at 4 and 1 -> only (head=0, tail=4) is adjacent but 4
    # is missed, so the CSP becomes inconsistent and the agent falls back.
    agent.observe(Observation(salvo=(0, 1, 4), hits=(True, False, False), reveal=None, radar=None))
    assert agent.hit_cells == [0]
    assert set(agent.miss_cells) == {1, 4}
    # A valid reveal yields exactly the true adjacent pair.
    reveal_state = None
    for state in np.flatnonzero(tables.valid_state):
        pair = (int(tables.head_cell[state]), int(tables.tail_cell[state]))
        if pair == (0, 1):
            reveal_state = int(state)
            break
    assert reveal_state is not None
    agent.observe(Observation(salvo=(0, 1), hits=(False, False), reveal=reveal_state, radar=None))
    assert sorted(agent.hit_cells) == [0, 1]
    assert agent.miss_cells == []
    salvo = agent.choose_salvo()
    assert set(salvo) == {0, 1}
    assert sorted(agent.last_solutions[0]) == [0, 1]


# ---------------------------------------------------------------------------
# LOGIC
# ---------------------------------------------------------------------------
def test_dpll_sat_basic_formulas() -> None:
    assert dpll_sat([(1, 2), (-1, 2), (1, -2)]) is True
    assert dpll_sat([(1,), (-1,)]) is False
    assert dpll_sat([(1, 2), (-1, 2), (-2,)]) is False
    assert dpll_sat([(1, 2)], assumptions={1: False, 2: False}) is False
    assert dpll_sat([(1, 2)], assumptions={1: False}) is True
    assert dpll_sat([]) is True


def test_logic_agent_kb_entails_revealed_cells() -> None:
    tables = get_tables(4, False)
    cfg = Config(n=4, k=2, agent="LOGIC", enemy="E1")
    agent = make_agent("LOGIC", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, LogicAgent)
    # Reveal the ship at cells 0 and 1: all other placements are ruled out.
    reveal_state = None
    for state in np.flatnonzero(tables.valid_state):
        pair = sorted((int(tables.head_cell[state]), int(tables.tail_cell[state])))
        if pair == [0, 1]:
            reveal_state = int(state)
            break
    assert reveal_state is not None
    agent.observe(Observation(salvo=(0, 1), hits=(False, False), reveal=reveal_state, radar=None))
    salvo = agent.choose_salvo()
    assert set(salvo) == {0, 1}
    assert set(agent.last_entailed) == {0, 1}
    assert set(agent.last_possible) == {0, 1}
    # A miss rules placements out and the KB stays consistent.
    agent.observe(Observation(salvo=(5,), hits=(False,), reveal=None, radar=None))
    assert agent.miss_cells == [5]


# ---------------------------------------------------------------------------
# GA
# ---------------------------------------------------------------------------
def test_ga_operators_and_scoring_helpers(tmp_path) -> None:
    rng = np.random.default_rng(0)
    genome = normalise_genome([2.0, 1.0, 1.0])
    assert sum(genome) == pytest.approx(1.0)
    assert all(v > 0 for v in genome)
    child = crossover(genome, DEFAULT_GENOME, rng)
    assert sum(child) == pytest.approx(1.0) and len(child) == 3
    mutated = mutate(genome, rng, rate=1.0)
    assert sum(mutated) == pytest.approx(1.0) and len(mutated) == 3
    tables = get_tables(5, False)
    features = feature_matrix(tables, anchor=(12,))
    assert features.shape == (25, 3)
    scores = heuristic_scores(tables, anchor=(12,), shot_cells={0, 1}, genome=genome)
    assert scores[0] == -np.inf and scores[1] == -np.inf
    assert np.isfinite(scores[2:]).all()
    # Save/load round-trip.
    path = tmp_path / "genome.json"
    save_genome(genome, path)
    assert load_genome(path) == pytest.approx(genome)


def test_ga_agent_updates_anchor_on_contact() -> None:
    tables = get_tables(5, False)
    cfg = Config(n=5, k=2, agent="GA", enemy="E2")
    agent = make_agent("GA", cfg, tables, np.random.default_rng(0))
    assert isinstance(agent, GAAgent)
    salvo = agent.choose_salvo()
    assert len(set(salvo)) == 2
    agent.observe(Observation(salvo=tuple(salvo), hits=(True, False), reveal=None, radar=None))
    assert agent.anchor == (salvo[0],)
    # Already-shot cells are never chosen again while other cells remain.
    second = agent.choose_salvo()
    assert not set(salvo) & set(second)
    # Genome weights sum to one.
    assert sum(agent.genome) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# HMM motion prediction is an advantage on the moving-enemy benchmark
# ---------------------------------------------------------------------------
def test_hmm_beats_bayes_on_small_seeded_sample() -> None:
    base = Config(
        n=6, k=2, ship_hp=2, max_turns=20, mode="A", enemy="E1", seed=1000
    )
    games = 10
    bayes = [Match(base.with_(agent="BAYES"), seed=1000, game_index=i) for i in range(games)]
    hmm = [Match(base.with_(agent="HMM"), seed=1000, game_index=i) for i in range(games)]
    for group in (bayes, hmm):
        for match in group:
            while not match.done:
                match.step()
    mean_bayes = float(np.mean([m.shells for m in bayes]))
    mean_hmm = float(np.mean([m.shells for m in hmm]))
    assert mean_hmm < mean_bayes, (mean_hmm, mean_bayes)
    # Both agents see identical seeded starting positions.
    starts_a = [Game(base, seed=1000, game_index=i).state for i in range(games)]
    starts_b = [Game(base, seed=1000, game_index=i).state for i in range(games)]
    assert starts_a == starts_b
