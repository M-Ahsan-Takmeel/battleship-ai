"""Board geometry and the slow, obvious reference model.

Coordinate system
-----------------
Row ``0`` is the top (north) row, column ``0`` is the left (west) column.
A cell is flattened to ``row * n + col``.

Hidden state
------------
The ship is a head cell plus a heading ``d`` in ``{0: N, 1: E, 2: S, 3: W}``.
The tail cell sits one step *behind* the head, i.e. ``head - direction[d]``.
There are ``4 * n * n`` states, indexed ``state = head_cell * 4 + d``.
States whose tail would lie off the board are invalid and never occur.

This module deliberately contains plain-loop reference implementations.  The
fast vectorised tables in :mod:`battleship.transitions` are unit-tested
against them.
"""

from __future__ import annotations

# Heading order matters: turning "left" decrements the index and turning
# "right" increments it (modulo 4) in screen coordinates.
HEADINGS: tuple[str, ...] = ("N", "E", "S", "W")
HEADING_ARROWS: tuple[str, ...] = ("^", ">", "v", "<")
HEADING_VECTORS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))

# Action indices.
FORWARD = 0
LEFT = 1
RIGHT = 2
BACKWARD = 3
ALL_ACTIONS: tuple[int, ...] = (FORWARD, LEFT, RIGHT, BACKWARD)
ACTION_NAMES: tuple[str, ...] = ("forward", "left", "right", "backward")


def cell_to_rc(n: int, cell: int) -> tuple[int, int]:
    """Convert flat cell index to ``(row, col)``."""
    return divmod(int(cell), n)


def rc_to_cell(n: int, row: int, col: int) -> int:
    """Convert ``(row, col)`` to flat cell index (caller checks bounds)."""
    return row * n + col


def in_bounds(n: int, row: int, col: int) -> bool:
    """True iff ``(row, col)`` lies on the ``n x n`` board."""
    return 0 <= row < n and 0 <= col < n


def heading_index(heading: str) -> int:
    """Convert ``'N'/'E'/'S'/'W'`` to its integer index."""
    return HEADINGS.index(heading.upper())


def is_valid_state(n: int, head_cell: int, heading: int) -> bool:
    """A state is valid iff both head and tail are on the board."""
    if not 0 <= head_cell < n * n or not 0 <= heading < 4:
        return False
    row, col = cell_to_rc(n, head_cell)
    dr, dc = HEADING_VECTORS[heading]
    return in_bounds(n, row - dr, col - dc)


def tail_cell_of(n: int, head_cell: int, heading: int) -> int:
    """Flat cell index of the tail for a (not necessarily valid) state.

    Raises ``ValueError`` if the tail is off the board.
    """
    row, col = cell_to_rc(n, head_cell)
    dr, dc = HEADING_VECTORS[heading]
    tr, tc = row - dr, col - dc
    if not in_bounds(n, tr, tc):
        raise ValueError("tail lies off the board")
    return rc_to_cell(n, tr, tc)


def neighbors_of_cell(n: int, cell: int) -> list[int]:
    """Orthogonally adjacent in-board cells (2 to 4 neighbours)."""
    row, col = cell_to_rc(n, cell)
    result = []
    for dr, dc in HEADING_VECTORS:
        nr, nc = row + dr, col + dc
        if in_bounds(n, nr, nc):
            result.append(rc_to_cell(n, nr, nc))
    return result


def reference_state_cells(n: int, state: int) -> tuple[int, int]:
    """Return ``(head_cell, tail_cell)`` of a valid state (slow reference)."""
    head = state // 4
    heading = state % 4
    if not is_valid_state(n, head, heading):
        raise ValueError(f"invalid state {state} for board size {n}")
    return head, tail_cell_of(n, head, heading)


def reference_next_state(
    n: int,
    state: int,
    action: int,
    allow_backward: bool = True,
) -> int | None:
    """Slow, explicit transition function used as test oracle.

    Returns the next state index, or ``None`` if the action is illegal or not
    offered (backward when ``allow_backward`` is False).
    """
    if not 0 <= state < 4 * n * n:
        return None
    head = state // 4
    d = state % 4
    if not is_valid_state(n, head, d):
        return None
    row, col = cell_to_rc(n, head)
    dr, dc = HEADING_VECTORS[d]

    if action == FORWARD:
        # Move 2 cells straight ahead; tail follows one cell behind the head.
        new_d = d
        new_row, new_col = row + 2 * dr, col + 2 * dc
    elif action == LEFT:
        # Pivot 90 degrees counter-clockwise around the head, then move 2.
        new_d = (d - 1) % 4
        ndr, ndc = HEADING_VECTORS[new_d]
        new_row, new_col = row + 2 * ndr, col + 2 * ndc
    elif action == RIGHT:
        # Pivot 90 degrees clockwise around the head, then move 2.
        new_d = (d + 1) % 4
        ndr, ndc = HEADING_VECTORS[new_d]
        new_row, new_col = row + 2 * ndr, col + 2 * ndc
    elif action == BACKWARD:
        if not allow_backward:
            return None
        # Move only 1 cell towards the tail; heading unchanged.
        new_d = d
        new_row, new_col = row - dr, col - dc
    else:
        return None

    if not in_bounds(n, new_row, new_col):
        return None
    # The resulting tail sits one cell behind the new head.
    ndr, ndc = HEADING_VECTORS[new_d]
    if not in_bounds(n, new_row - ndr, new_col - ndc):
        return None
    return rc_to_cell(n, new_row, new_col) * 4 + new_d
