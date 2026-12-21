"""Phase 1 tests: Game rules, reveal, radar, determinism."""

from __future__ import annotations

import math

import numpy as np
import pytest

from battleship.config import Config
from battleship.game import Game, spawn_rngs
from battleship.geometry import (
    BACKWARD,
    FORWARD,
    HEADING_VECTORS,
    LEFT,
    RIGHT,
    cell_to_rc,
    neighbors_of_cell,
)
from battleship.transitions import get_tables


def filler_cells(game: Game, exclude: set[int], count: int) -> list[int]:
    return [c for c in range(game.n * game.n) if c not in exclude][:count]


def outcome_signature(outcomes):
    return [
        (o.turn, o.salvo, o.hits, o.damage, o.hp_after, o.sunk, o.reveal,
         o.state_before, o.moved, o.action, o.state_after, o.radar)
        for o in outcomes
    ]


def play_fixed(config: Config, seed: int, game_index: int, turns: int, salvo_fn):
    game = Game(config, seed=seed, game_index=game_index)
    outcomes = []
    for _ in range(turns):
        if game.done:
            break
        outcomes.append(game.play_turn(salvo_fn(game)))
    return game, outcomes


# ---------------------------------------------------------------------------
# Salvo damage, sinking, validation
# ---------------------------------------------------------------------------
def test_salvo_deals_up_to_two_damage() -> None:
    cfg = Config(n=6, k=2, ship_hp=5, max_turns=30, agent="HMM", enemy="E0", seed=5)
    game = Game(cfg)
    head, tail = game.head, game.tail
    out = game.play_turn([head, tail])
    assert out.hits == (True, True)
    assert out.damage == 2
    assert out.hp_after == 3
    assert not out.sunk and not game.done
    assert game.shells == 2 and game.turn == 1

    # With k=5 and the two ship cells plus three misses the damage is still 2.
    cfg2 = cfg.with_(k=5)
    game2 = Game(cfg2)
    others = filler_cells(game2, {game2.head, game2.tail}, 3)
    out2 = game2.play_turn([game2.head, game2.tail] + others)
    assert out2.hits == (True, True, False, False, False)
    assert out2.damage == 2
    assert out2.hp_after == 3


def test_single_hit_deals_one_damage() -> None:
    cfg = Config(n=6, k=3, ship_hp=3, max_turns=30, agent="HMM", enemy="E0", seed=5)
    game = Game(cfg)
    head, tail = game.head, game.tail
    others = filler_cells(game, {head, tail}, 2)
    out = game.play_turn([tail, others[0], others[1]])  # hit only the tail
    assert out.hits == (True, False, False)
    assert out.damage == 1
    assert out.hp_after == 2


@pytest.mark.parametrize("ship_hp", [1, 2, 3, 4, 5])
def test_sunk_at_zero_hp_for_several_hp_values(ship_hp: int) -> None:
    cfg = Config(
        n=6, k=2, ship_hp=ship_hp, max_turns=30, agent="HMM", enemy="E0", seed=9
    )
    game = Game(cfg)
    outcomes = []
    while not game.done:
        # Oracle cheat: always fire at both current ship cells (2 damage).
        outcomes.append(game.play_turn([game.head, game.tail]))
        assert game.turn < 10
    expected_turns = math.ceil(ship_hp / 2)
    assert game.sunk and game.outcome == "sunk"
    assert game.turn == expected_turns
    assert game.hp == 0
    assert game.shells == expected_turns * 2
    assert outcomes[-1].sunk and outcomes[-1].hp_after == 0
    for out in outcomes[:-1]:
        assert not out.sunk and out.hp_after > 0
        assert out.damage <= 2
    assert all(not out.sunk for out in outcomes[:-1])


def test_hits_never_exceed_two_and_hp_not_negative() -> None:
    cfg = Config(n=5, k=4, ship_hp=1, max_turns=10, agent="HMM", enemy="E0", seed=1)
    game = Game(cfg)
    salvo = [game.head, game.tail] + filler_cells(game, {game.head, game.tail}, 2)
    out = game.play_turn(salvo)
    assert out.damage == 2 and out.hp_after == 0 and out.sunk
    assert game.hp == 0


def test_distinct_shells_and_validity_enforced() -> None:
    cfg = Config(n=5, k=2, ship_hp=3, max_turns=10, agent="HMM", enemy="E0", seed=3)
    game = Game(cfg)
    state_before = game.state
    with pytest.raises(ValueError):
        game.play_turn([4, 4])  # duplicate
    with pytest.raises(ValueError):
        game.play_turn([4])  # too short
    with pytest.raises(ValueError):
        game.play_turn([4, 5, 6])  # too long
    with pytest.raises(ValueError):
        game.play_turn([4, 25])  # off board
    with pytest.raises(ValueError):
        game.play_turn([-1, 4])
    # failed attempts must not touch the game
    assert game.turn == 0 and game.shells == 0 and not game.done
    assert game.state == state_before and game.hp == cfg.ship_hp


# ---------------------------------------------------------------------------
# Movement rules verified on real game outcomes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("allow_backward", [False, True])
def test_game_moves_obey_geometry(allow_backward: bool) -> None:
    n = 6
    cfg = Config(
        n=n, k=2, ship_hp=10_000, max_turns=25, mode="A",
        agent="HMM", enemy="E0", allow_backward=allow_backward,
    )
    tables = get_tables(n, allow_backward)
    actions_seen = set()
    for seed in range(12):
        game, outcomes = play_fixed(cfg, seed, 0, 25, lambda g: [0, 1])
        assert game.outcome == "limit" and game.turn == 25
        for out in outcomes:
            if not out.moved:
                assert out.action is None
                assert out.state_after == out.state_before
                continue
            action = out.action
            assert action in tables.possible_actions
            actions_seen.add(action)
            assert tables.valid[action, out.state_before]
            assert tables.next_state[action, out.state_before] == out.state_after
            s0, s1 = out.state_before, out.state_after
            old_head = cell_to_rc(n, int(tables.head_cell[s0]))
            old_tail = cell_to_rc(n, int(tables.tail_cell[s0]))
            new_head = cell_to_rc(n, int(tables.head_cell[s1]))
            new_tail = cell_to_rc(n, int(tables.tail_cell[s1]))
            d = int(tables.heading[s0])
            nd = int(tables.heading[s1])
            vx, vy = HEADING_VECTORS[nd]
            if action == FORWARD:
                assert nd == d
                assert new_head == (old_head[0] + 2 * vx, old_head[1] + 2 * vy)
                # old cells are left completely
                assert {old_head, old_tail}.isdisjoint({new_head, new_tail})
            elif action == LEFT:
                assert nd == (d - 1) % 4
                # pivot around the old head, then move 2 in the new heading
                assert new_head == (old_head[0] + 2 * vx, old_head[1] + 2 * vy)
                assert new_tail == (old_head[0] + vx, old_head[1] + vy)
            elif action == RIGHT:
                assert nd == (d + 1) % 4
                assert new_head == (old_head[0] + 2 * vx, old_head[1] + 2 * vy)
                assert new_tail == (old_head[0] + vx, old_head[1] + vy)
            elif action == BACKWARD:
                assert nd == d
                assert new_head == (old_head[0] - vx, old_head[1] - vy)
                assert new_tail == (old_head[0] - 2 * vx, old_head[1] - 2 * vy)
            # ship always stays on the board
            for r, c in (new_head, new_tail):
                assert 0 <= r < n and 0 <= c < n
    assert actions_seen == set(tables.possible_actions), actions_seen
    if not allow_backward:
        assert BACKWARD not in actions_seen
    else:
        assert BACKWARD in actions_seen


def test_turn_limit_ends_game() -> None:
    cfg = Config(n=6, k=1, ship_hp=1000, max_turns=4, agent="HMM", enemy="E0", seed=2)
    game = Game(cfg)
    outcomes = []
    while not game.done:
        outcomes.append(game.play_turn([0]))
    assert len(outcomes) == 4
    assert game.turn == 4 and game.shells == 4
    assert game.outcome == "limit" and not game.sunk
    assert outcomes[-1].moved is False and outcomes[-1].radar is None
    with pytest.raises(RuntimeError):
        game.play_turn([0])


# ---------------------------------------------------------------------------
# Reveal
# ---------------------------------------------------------------------------
def test_reveal_rate_about_one_in_thirty() -> None:
    n = 6
    cfg = Config(
        n=n, k=1, ship_hp=1_000_000, max_turns=60, mode="A",
        reveal_p=1.0 / 30.0, agent="HMM", enemy="E0",
    )
    reveals = 0
    salvos = 0
    for game_index in range(250):
        game = Game(cfg, seed=2024, game_index=game_index)
        for t in range(60):
            cell = (t * 7 + game_index) % (n * n)
            out = game.play_turn([cell])
            salvos += 1
            if out.reveal is not None:
                reveals += 1
                # Reveal is the pre-move state, with both cells and heading
                assert out.reveal == out.state_before
                assert bool(get_tables(n, False).valid_state[out.reveal])
    fraction = reveals / salvos
    assert salvos == 15000
    # binomial: p=1/30, sd of fraction ~ 0.00147; allow ~ +/- 0.007
    assert 0.025 < fraction < 0.043, fraction


def test_reveal_probability_extremes() -> None:
    base = Config(n=6, k=1, ship_hp=1000, max_turns=5, agent="HMM", enemy="E0")
    game0 = Game(base.with_(reveal_p=0.0), seed=1)
    game1 = Game(base.with_(reveal_p=1.0), seed=1)
    for t in range(5):
        out0 = game0.play_turn([t])
        out1 = game1.play_turn([t])
        assert out0.reveal is None
        assert out1.reveal == out1.state_before


# ---------------------------------------------------------------------------
# Radar
# ---------------------------------------------------------------------------
def test_mode_b_radar_accuracy_about_70_percent() -> None:
    n = 6
    cfg = Config(
        n=n, k=1, ship_hp=1_000_000, max_turns=60, mode="B", radar_p=0.7,
        agent="HMM", enemy="E0",
    )
    correct = 0
    total = 0
    for game_index in range(250):
        game = Game(cfg, seed=777, game_index=game_index)
        for t in range(60):
            cell = (t * 5 + game_index) % (n * n)
            out = game.play_turn([cell])
            if not out.moved:
                # final turn of the game: no move and therefore no radar
                assert out.radar is None
                continue
            assert out.radar is not None
            true_head = int(get_tables(n, False).head_cell[out.state_after])
            total += 1
            if out.radar == true_head:
                correct += 1
            else:
                assert out.radar in neighbors_of_cell(n, true_head)
    fraction = correct / total
    assert total == 250 * 59
    assert 0.675 < fraction < 0.725, fraction


def test_mode_a_has_no_radar_and_radar_extremes() -> None:
    base = Config(n=6, k=1, ship_hp=1000, max_turns=6, agent="HMM", enemy="E0")
    # Mode A never reports radar
    game_a = Game(base.with_(mode="A"), seed=5)
    for t in range(5):
        out_a = game_a.play_turn([t])
        assert out_a.moved and out_a.radar is None
    # radar_p=0: report is always a neighbour of the true head
    game0 = Game(base.with_(mode="B", radar_p=0.0), seed=5)
    # radar_p=1: report is always the true head
    game1 = Game(base.with_(mode="B", radar_p=1.0), seed=5)
    for t in range(5):
        out0 = game0.play_turn([t])
        out1 = game1.play_turn([t])
        head0 = int(get_tables(6, False).head_cell[out0.state_after])
        head1 = int(get_tables(6, False).head_cell[out1.state_after])
        assert out0.radar in neighbors_of_cell(6, head0)
        assert out0.radar != head0
        assert out1.radar == head1


# ---------------------------------------------------------------------------
# Seeding and determinism
# ---------------------------------------------------------------------------
def test_spawn_rngs_deterministic_and_independent() -> None:
    a = spawn_rngs(42, 3)
    b = spawn_rngs(42, 3)
    assert len(a) == 5
    for x, y in zip(a, b):
        assert np.array_equal(x.random(5), y.random(5))
    # game index changes the streams
    c = spawn_rngs(42, 4)
    assert not np.array_equal(spawn_rngs(42, 3)[0].random(5), c[0].random(5))
    # drawing from the agent stream does not affect environment streams
    fresh = spawn_rngs(123, 0)
    expected = [g.random(10) for g in fresh[:4]]
    again = spawn_rngs(123, 0)
    _ = again[4].random(1000)
    _ = again[4].integers(0, 100, 500)
    for i in range(4):
        assert np.array_equal(expected[i], again[i].random(10))


def test_same_seed_same_environment_for_every_agent() -> None:
    from battleship.match import Match

    base = Config(n=6, k=2, ship_hp=1000, max_turns=6, enemy="E1", seed=11)
    initial_states = set()
    from battleship.config import AGENTS

    for agent in AGENTS:
        m = Match(base.with_(agent=agent), seed=11, game_index=0)
        initial_states.add(m.game.state)
    assert len(initial_states) == 1

    # If two different agents fire the same salvos, the environment (reveal,
    # enemy moves, radar) reacts identically.
    cfg = base.with_(mode="B", enemy="E2")
    fixed = [0, 1]
    games = [Game(cfg, seed=11, game_index=0) for _ in range(2)]
    sigs = []
    for g in games:
        outs = []
        for _ in range(6):
            outs.append(g.play_turn(fixed))
        sigs.append(outcome_signature(outs))
    assert sigs[0] == sigs[1]


@pytest.mark.parametrize("agent", ["HMM", "QL"])
def test_same_seed_reproduces_full_match(agent: str) -> None:
    from battleship.match import Match

    cfg = Config(n=6, k=2, ship_hp=3, max_turns=20, agent=agent, enemy="E2", seed=99)
    histories = []
    for _ in range(2):
        m = Match(cfg, seed=99, game_index=5)
        while not m.done:
            m.step()
        histories.append(
            (outcome_signature(m.history), m.game.state, m.game.hp, m.shells)
        )
    assert histories[0] == histories[1]


def test_initial_states_are_valid_and_vary() -> None:
    cfg = Config(n=6, k=2, ship_hp=3, max_turns=5, agent="HMM", enemy="E0")
    tables = get_tables(6, False)
    starts = set()
    for game_index in range(50):
        game = Game(cfg, seed=1, game_index=game_index)
        assert bool(tables.valid_state[game.state])
        head, tail = game.render_cells()
        assert 0 <= head < 36 and 0 <= tail < 36 and head != tail
        starts.add(game.state)
    assert len(starts) > 10
