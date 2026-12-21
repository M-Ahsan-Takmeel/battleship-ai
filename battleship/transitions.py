"""Vectorised transition tables for the hidden ship state.

For a board of side ``n`` there are ``S = 4*n*n`` hidden states
``(head cell, heading)`` and four actions (forward, left, right, backward).
All tables are built once with numpy broadcasting, cached per
``(n, allow_backward)`` and marked read-only.  The tables are validated in the
tests against the slow reference implementation in
:mod:`battleship.geometry`.

Table shapes
------------
``next_state[a, s]``
    State reached from ``s`` with action ``a``; ``-1`` when illegal.
``valid[a, s]``
    Whether action ``a`` is legal from state ``s`` (all False for backward
    when backward moves are disabled, and for invalid states).
``cover[s, c]``
    Whether valid state ``s`` occupies cell ``c`` (head or tail).  Used for
    marginals (``belief @ cover``) and for hit/miss updates.
``dist_matrix[c1, c2]``
    Manhattan distance between any two cells.  Used by the enemy models and
    by the shared transition-table layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .geometry import ALL_ACTIONS, BACKWARD, FORWARD, HEADING_VECTORS, LEFT, RIGHT


@dataclass(frozen=True)
class TransitionTables:
    """Precomputed, read-only lookup tables for one board size."""

    n: int
    allow_backward: bool
    num_states: int
    num_cells: int
    possible_actions: tuple[int, ...]

    head_cell: np.ndarray  # (S,) int32
    tail_cell: np.ndarray  # (S,) int32, 0 for invalid states (masked by valid_state)
    heading: np.ndarray  # (S,) int32
    valid_state: np.ndarray  # (S,) bool

    next_state: np.ndarray  # (4, S) int32, -1 where illegal
    valid: np.ndarray  # (4, S) bool
    legal_count: np.ndarray  # (S,) int32
    # Precomputed index lists for fast belief propagation:
    # src_idx[a] = states where action a is legal, dst_idx[a] = their successors.
    src_idx: tuple[np.ndarray, ...]
    dst_idx: tuple[np.ndarray, ...]
    # All transitions concatenated (for a single np.bincount per prediction).
    flat_src: np.ndarray
    flat_dst: np.ndarray
    flat_action: np.ndarray
    # next_state transposed to (S, 4) with illegal entries pointing at a
    # sentinel row S (used by the vectorised enemy probability computation).
    next_state_t: np.ndarray

    cover: np.ndarray  # (S, C) bool
    dist_matrix: np.ndarray  # (C, C) int32

    @property
    def num_actions(self) -> int:
        """Number of action columns (always 4; disabled ones are invalid)."""
        return self.next_state.shape[0]

    @property
    def num_valid_states(self) -> int:
        """Count of states with both ship cells on the board."""
        return int(self.valid_state.sum())


def _freeze(array: np.ndarray) -> np.ndarray:
    """Mark a numpy array read-only so shared cached tables cannot change."""
    array.setflags(write=False)
    return array


def build_transitions(n: int, allow_backward: bool) -> TransitionTables:
    """Build all lookup tables for board size ``n`` using numpy broadcasting."""
    num_cells = n * n
    num_states = 4 * num_cells

    # --- enumerate the S = 4*n*n states -----------------------------------
    # State index s = head_cell * 4 + heading.
    head = np.repeat(np.arange(num_cells, dtype=np.int32), 4)
    heading = np.tile(np.arange(4, dtype=np.int32), num_cells)
    rows = (head // n).astype(np.int32)
    cols = (head % n).astype(np.int32)

    dr = np.array([v[0] for v in HEADING_VECTORS], dtype=np.int32)  # [N,E,S,W]
    dc = np.array([v[1] for v in HEADING_VECTORS], dtype=np.int32)

    # Tail = head - direction: the tail hangs behind the head.
    tail_rows = rows - dr[heading]
    tail_cols = cols - dc[heading]
    valid_state = (
        (tail_rows >= 0) & (tail_rows < n) & (tail_cols >= 0) & (tail_cols < n)
    )
    tail = np.where(valid_state, tail_rows * n + tail_cols, 0).astype(np.int32)

    # --- transition of every action from every state ----------------------
    next_state = np.full((4, num_states), -1, dtype=np.int32)
    valid = np.zeros((4, num_states), dtype=bool)

    # For each action: target heading, target head row/col.
    # forward  : heading unchanged, head + 2*dir
    # left     : heading - 1 (mod 4), pivot at head then head + 2*new_dir
    # right    : heading + 1 (mod 4), pivot at head then head + 2*new_dir
    # backward : heading unchanged, head - 1*dir (towards the tail)
    target_heading = {
        FORWARD: heading,
        LEFT: (heading - 1) % 4,
        RIGHT: (heading + 1) % 4,
        BACKWARD: heading,
    }
    for action in ALL_ACTIONS:
        if action == BACKWARD and not allow_backward:
            continue  # action not offered: stays invalid
        new_d = target_heading[action]
        ndr = dr[new_d]
        ndc = dc[new_d]
        if action == BACKWARD:
            new_r = rows - ndr
            new_c = cols - ndc
        else:
            new_r = rows + 2 * ndr
            new_c = cols + 2 * ndc
        # Final head and final tail (one cell behind the new head) must fit.
        tail_r = new_r - ndr
        tail_c = new_c - ndc
        ok = (
            valid_state
            & (new_r >= 0)
            & (new_r < n)
            & (new_c >= 0)
            & (new_c < n)
            & (tail_r >= 0)
            & (tail_r < n)
            & (tail_c >= 0)
            & (tail_c < n)
        )
        new_head = new_r * n + new_c
        next_state[action] = np.where(ok, new_head * 4 + new_d, -1).astype(np.int32)
        valid[action] = ok

    legal_count = valid.sum(axis=0).astype(np.int32)

    # Index lists for np.bincount based belief propagation.
    src_idx_list = []
    dst_idx_list = []
    for action in ALL_ACTIONS:
        src = np.flatnonzero(valid[action]).astype(np.intp)
        src_idx_list.append(_freeze(src))
        dst_idx_list.append(_freeze(next_state[action, src].astype(np.intp)))

    flat_src = _freeze(np.concatenate(src_idx_list).astype(np.intp))
    flat_dst = _freeze(np.concatenate(dst_idx_list).astype(np.intp))
    flat_action = _freeze(
        np.concatenate(
            [np.full(s.size, a, dtype=np.intp) for a, s in enumerate(src_idx_list)]
        )
    )
    # (S, 4) lookup table; illegal transitions map to the sentinel index S.
    next_state_t = _freeze(
        np.where(next_state.T >= 0, next_state.T, num_states).astype(np.int32)
    )

    # --- coverage matrix: which states occupy which cells ------------------
    cover = np.zeros((num_states, num_cells), dtype=bool)
    valid_idx = np.flatnonzero(valid_state)
    cover[valid_idx, head[valid_idx]] = True
    cover[valid_idx, tail[valid_idx]] = True

    # --- pairwise Manhattan distances --------------------------------------
    r = np.arange(n, dtype=np.int32)
    all_rows = np.repeat(r, n)
    all_cols = np.tile(r, n)
    dist_matrix = (
        np.abs(all_rows[:, None] - all_rows[None, :])
        + np.abs(all_cols[:, None] - all_cols[None, :])
    ).astype(np.int32)

    possible_actions = (FORWARD, LEFT, RIGHT, BACKWARD) if allow_backward else (
        FORWARD,
        LEFT,
        RIGHT,
    )

    return TransitionTables(
        n=n,
        allow_backward=allow_backward,
        num_states=num_states,
        num_cells=num_cells,
        possible_actions=possible_actions,
        head_cell=_freeze(head),
        tail_cell=_freeze(tail),
        heading=_freeze(heading),
        valid_state=_freeze(valid_state),
        next_state=_freeze(next_state),
        valid=_freeze(valid),
        legal_count=_freeze(legal_count),
        src_idx=tuple(src_idx_list),
        dst_idx=tuple(dst_idx_list),
        flat_src=flat_src,
        flat_dst=flat_dst,
        flat_action=flat_action,
        next_state_t=next_state_t,
        cover=_freeze(cover),
        dist_matrix=_freeze(dist_matrix),
    )


@lru_cache(maxsize=32)
def get_tables(n: int, allow_backward: bool = False) -> TransitionTables:
    """Cached access to the transition tables for ``(n, allow_backward)``."""
    return build_transitions(n, bool(allow_backward))


def table_memory_bytes(tables: TransitionTables) -> int:
    """Total bytes used by the precomputed tables (for the memory report)."""
    arrays = (
        tables.head_cell,
        tables.tail_cell,
        tables.heading,
        tables.valid_state,
        tables.next_state,
        tables.valid,
        tables.legal_count,
        *tables.src_idx,
        *tables.dst_idx,
        tables.flat_src,
        tables.flat_dst,
        tables.flat_action,
        tables.next_state_t,
        tables.cover,
        tables.dist_matrix,
    )
    return int(sum(a.nbytes for a in arrays))


def belief_memory_bytes(tables: TransitionTables) -> int:
    """Bytes of one float64 belief vector (one entry per hidden state)."""
    return int(tables.num_states * np.dtype(np.float64).itemsize)
