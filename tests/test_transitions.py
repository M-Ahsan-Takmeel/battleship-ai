"""Phase 1 tests: geometry and vectorised transition tables."""

from __future__ import annotations

import numpy as np
import pytest

from battleship.config import Config
from battleship.geometry import (
    BACKWARD,
    FORWARD,
    HEADING_VECTORS,
    LEFT,
    RIGHT,
    cell_to_rc,
    is_valid_state,
    neighbors_of_cell,
    rc_to_cell,
    reference_next_state,
    reference_state_cells,
)
from battleship.transitions import (
    belief_memory_bytes,
    get_tables,
    table_memory_bytes,
)


def state_of(n: int, row: int, col: int, heading: int) -> int:
    return rc_to_cell(n, row, col) * 4 + heading


# ---------------------------------------------------------------------------
# Geometry for all four headings
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "heading,expected_tail",
    [
        (0, (6, 5)),  # N: tail is south of the head
        (1, (5, 4)),  # E: tail is west of the head
        (2, (4, 5)),  # S: tail is north of the head
        (3, (5, 6)),  # W: tail is east of the head
    ],
)
def test_tail_follows_heading(heading: int, expected_tail: tuple[int, int]) -> None:
    n = 10
    tables = get_tables(n, False)
    state = state_of(n, 5, 5, heading)
    expected_head = rc_to_cell(n, 5, 5)
    expected_tail_cell = rc_to_cell(n, *expected_tail)
    assert tables.valid_state[state]
    assert int(tables.head_cell[state]) == expected_head
    assert int(tables.tail_cell[state]) == expected_tail_cell
    assert reference_state_cells(n, state) == (expected_head, expected_tail_cell)
    # Tail is exactly head - direction
    dr, dc = HEADING_VECTORS[heading]
    hr, hc = cell_to_rc(n, int(tables.head_cell[state]))
    tr, tc = cell_to_rc(n, int(tables.tail_cell[state]))
    assert (tr, tc) == (hr - dr, hc - dc)


def test_heading_arrow_matches_vector_for_all_four_headings() -> None:
    # Explicit geometry check that each heading points in the expected direction
    assert HEADING_VECTORS == ((-1, 0), (0, 1), (1, 0), (0, -1))


# ---------------------------------------------------------------------------
# Forward / turn / backward transitions
# ---------------------------------------------------------------------------
def test_forward_moves_two_cells_and_clears_old_cells() -> None:
    n = 10
    tables = get_tables(n, False)
    for heading in range(4):
        state = state_of(n, 5, 5, heading)
        nxt = int(tables.next_state[FORWARD, state])
        assert tables.valid[FORWARD, state]
        assert nxt == reference_next_state(n, state, FORWARD)
        old_cells = set(reference_state_cells(n, state))
        new_cells = set(reference_state_cells(n, nxt))
        assert old_cells.isdisjoint(new_cells), "forward must leave both old cells"
        old_head = np.array(cell_to_rc(n, int(tables.head_cell[state])))
        new_head = np.array(cell_to_rc(n, int(tables.head_cell[nxt])))
        dr, dc = HEADING_VECTORS[heading]
        assert tuple(new_head - old_head) == (2 * dr, 2 * dc)
        assert int(tables.heading[nxt]) == heading


@pytest.mark.parametrize("heading,turn_action,new_heading", [
    (0, LEFT, 3), (1, LEFT, 0), (2, LEFT, 1), (3, LEFT, 2),
    (0, RIGHT, 1), (1, RIGHT, 2), (2, RIGHT, 3), (3, RIGHT, 0),
])
def test_turn_pivots_around_head_then_moves_two(
    heading: int, turn_action: int, new_heading: int
) -> None:
    n = 10
    tables = get_tables(n, False)
    state = state_of(n, 5, 5, heading)
    nxt = int(tables.next_state[turn_action, state])
    assert tables.valid[turn_action, state]
    assert nxt == reference_next_state(n, state, turn_action)
    old_head = int(tables.head_cell[state])
    new_head = int(tables.head_cell[nxt])
    new_tail = int(tables.tail_cell[nxt])
    dr, dc = HEADING_VECTORS[new_heading]
    hr, hc = cell_to_rc(n, old_head)
    # After pivoting around the head, the tail would be at head - new_dir.
    # Then the ship moves two cells in the new heading.
    assert cell_to_rc(n, new_head) == (hr + 2 * dr, hc + 2 * dc)
    assert cell_to_rc(n, new_tail) == (hr + dr, hc + dc)
    assert int(tables.heading[nxt]) == new_heading
    # Tail passes through one of the old head's neighbours in the new direction
    assert new_tail in neighbors_of_cell(n, old_head)


@pytest.mark.parametrize("heading,tail_step", [
    (0, (1, 0)), (1, (0, -1)), (2, (-1, 0)), (3, (0, 1)),
])
def test_backward_moves_one_cell_towards_tail(
    heading: int, tail_step: tuple[int, int]
) -> None:
    n = 10
    tables = get_tables(n, True)
    state = state_of(n, 5, 5, heading)
    nxt = int(tables.next_state[BACKWARD, state])
    assert tables.valid[BACKWARD, state]
    assert nxt == reference_next_state(n, state, BACKWARD, allow_backward=True)
    assert int(tables.heading[nxt]) == heading
    new_head = cell_to_rc(n, int(tables.head_cell[nxt]))
    assert new_head == (5 + tail_step[0], 5 + tail_step[1])


def test_backward_not_offered_when_disabled() -> None:
    n = 8
    tables = get_tables(n, False)
    assert not tables.valid[BACKWARD].any()
    assert (tables.next_state[BACKWARD] == -1).all()
    assert BACKWARD not in tables.possible_actions
    assert reference_next_state(n, state_of(n, 4, 4, 0), BACKWARD, allow_backward=False) is None


# ---------------------------------------------------------------------------
# Off-board blocking
# ---------------------------------------------------------------------------
def test_off_board_actions_are_blocked() -> None:
    n = 10
    tables = get_tables(n, True)
    # Forward off the board: head at (1, 8) facing east -> head would be (1, 10)
    s = state_of(n, 1, 8, 1)
    assert tables.valid_state[s]  # tail at (1, 7) is fine
    assert not tables.valid[FORWARD, s]
    assert tables.next_state[FORWARD, s] == -1
    assert reference_next_state(n, s, FORWARD, True) is None
    # Right turn from (8, 8) facing N -> new heading E -> head (8, 10) off board
    s2 = state_of(n, 8, 8, 0)
    assert not tables.valid[RIGHT, s2]
    # Backward: head (8, 5) facing N has tail (9, 5); moving back puts tail at (10, 5)
    s3 = state_of(n, 8, 5, 0)
    assert tables.valid_state[s3]
    assert not tables.valid[BACKWARD, s3]
    # Forward near the top edge: head (1, 5) facing S has tail (0, 5);
    # forward puts the head at (3, 5) and the tail at (2, 5): legal.
    s4 = state_of(n, 1, 5, 2)
    assert tables.valid[FORWARD, s4]
    # Left turn from head (0, 5) facing E pivots to N and leaves the board.
    s5 = state_of(n, 0, 5, 1)
    assert tables.valid_state[s5]
    assert not tables.valid[LEFT, s5]
    # Every invalid next_state entry is -1 and every valid one is a valid state
    valid_mask = tables.valid
    assert (tables.next_state[~valid_mask] == -1).all()
    nxt = tables.next_state[valid_mask]
    assert tables.valid_state[nxt].all()


def test_invalid_states_have_no_actions() -> None:
    n = 6
    tables = get_tables(n, True)
    invalid = ~tables.valid_state
    assert invalid.any()
    assert not tables.valid[:, invalid].any()
    assert (tables.legal_count[invalid] == 0).all()
    assert not tables.cover[invalid].any()


# ---------------------------------------------------------------------------
# State counts and table vs reference implementation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [4, 6, 10])
def test_state_counts(n: int) -> None:
    tables = get_tables(n, False)
    assert tables.num_states == 4 * n * n
    # Per heading, heads with the tail on board: n*(n-1)
    assert tables.num_valid_states == 4 * n * (n - 1)
    # Each cell has 2 cells (head/tail) in each of ... check cover sums to 2 * valid count
    assert int(tables.cover.sum()) == 2 * tables.num_valid_states
    head = tables.head_cell[tables.valid_state]
    tail = tables.tail_cell[tables.valid_state]
    assert (head != tail).all()
    # Adjacent cells: Manhattan distance between head and tail is exactly 1
    dist = tables.dist_matrix[head, tail]
    assert (dist == 1).all()


@pytest.mark.parametrize("n", [4, 5, 10])
@pytest.mark.parametrize("allow_backward", [False, True])
def test_tables_match_reference_implementation(n: int, allow_backward: bool) -> None:
    tables = get_tables(n, allow_backward)
    for state in range(4 * n * n):
        # validity
        head = state // 4
        heading = state % 4
        assert bool(tables.valid_state[state]) == is_valid_state(n, head, heading)
        for action in range(4):
            expected = reference_next_state(n, state, action, allow_backward)
            got = int(tables.next_state[action, state])
            assert (got == -1 and expected is None) or got == expected, (
                n, allow_backward, state, action, got, expected
            )
            assert bool(tables.valid[action, state]) == (expected is not None)


def test_cover_and_dist_matrix() -> None:
    n = 5
    tables = get_tables(n, True)
    for state in range(tables.num_states):
        if not tables.valid_state[state]:
            continue
        head, tail = reference_state_cells(n, state)
        assert tables.cover[state, head] and tables.cover[state, tail]
        assert int(tables.cover[state].sum()) == 2
    # Manhattan distances against brute force
    for a in range(n * n):
        ra, ca = cell_to_rc(n, a)
        for b in range(n * n):
            rb, cb = cell_to_rc(n, b)
            assert int(tables.dist_matrix[a, b]) == abs(ra - rb) + abs(ca - cb)


def test_tables_cached_and_read_only() -> None:
    tables = get_tables(10, False)
    assert get_tables(10, False) is tables
    with pytest.raises(ValueError):
        tables.next_state[0, 0] = 5
    with pytest.raises(ValueError):
        tables.valid[0, 0] = True


def test_memory_report_helper() -> None:
    tables = get_tables(10, False)
    assert tables.num_states == 400
    # 4 actions x 400 int32 next_state + 4 x 400 bool valid + ...
    assert table_memory_bytes(tables) > 4 * 400 * 4
    assert belief_memory_bytes(tables) == 400 * 8


def test_config_defaults_are_valid() -> None:
    cfg = Config()
    assert cfg.n == 10 and cfg.k == 3 and cfg.ship_hp == 3
    assert cfg.max_turns == 60
    assert cfg.mode == "A" and cfg.enemy == "E1"
    assert abs(cfg.reveal_p - 1 / 30) < 1e-12
    assert cfg.allow_backward is False
    assert cfg.num_states == 400
