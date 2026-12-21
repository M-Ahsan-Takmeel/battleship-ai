"""Search agent (Weeks 2-3: Uninformed and Informed Search).

The agent treats the board as a graph: each cell is a node and each node is
connected to its up/down/left/right neighbours.  It builds a search order over
the cells and fires at the first unshot cells in that order.

Supported methods (``Config.agent_method``):

``bfs``    breadth-first search (queue)          — uninformed
``dfs``    depth-first search (stack)            — uninformed
``ucs``    uniform-cost search (priority queue)  — uninformed
``astar``  A* search with Manhattan heuristic    — informed

In ``astar`` mode the last hit or revealed ship cell is the goal; the
heuristic ``h(cell) = Manhattan(cell, goal)`` guides the search toward it.
"""

from __future__ import annotations

import heapq
from collections import deque

from .agent_base import Agent, hit_miss_cells, revealed_cells
from .game import Observation


def neighbours(n: int, cell: int) -> list[int]:
    """Up/down/left/right neighbours of ``cell`` on an ``n x n`` board."""
    row, col = divmod(cell, n)
    result: list[int] = []
    if row > 0:
        result.append(cell - n)
    if col > 0:
        result.append(cell - 1)
    if col < n - 1:
        result.append(cell + 1)
    if row < n - 1:
        result.append(cell + n)
    return result


def manhattan(n: int, a: int, b: int) -> int:
    ar, ac = divmod(a, n)
    br, bc = divmod(b, n)
    return abs(ar - br) + abs(ac - bc)


def search_order(
    n: int,
    start: int,
    strategy: str,
    goal: int | None = None,
) -> list[int]:
    """Return the order in which cells are visited from ``start``.

    This is a compact, textbook implementation of BFS, DFS, UCS and A*.  All
    strategies visit every cell; they differ only in the order.
    """
    if strategy == "dfs":
        stack = [start]
        seen = {start}
        order: list[int] = []
        while stack:
            cell = stack.pop()
            order.append(cell)
            # Push in reverse so smaller cells are explored first.
            for nb in reversed(neighbours(n, cell)):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return order

    if strategy == "bfs":
        queue = deque([start])
        seen = {start}
        order = []
        while queue:
            cell = queue.popleft()
            order.append(cell)
            for nb in neighbours(n, cell):
                if nb not in seen:
                    seen.add(nb)
                    queue.append(nb)
        return order

    # UCS and A* both use a priority queue.  Edge cost = 1.
    counter = 0
    heap = [(0, counter, start)]
    best_cost = {start: 0}
    order = []
    while heap:
        priority, _, cell = heapq.heappop(heap)
        if cell not in best_cost:
            continue
        # UCS expands by path cost; A* adds the Manhattan heuristic.
        cost = best_cost.pop(cell)
        order.append(cell)
        for nb in neighbours(n, cell):
            new_cost = cost + 1
            if nb in best_cost and new_cost < best_cost[nb]:
                best_cost[nb] = new_cost
                counter += 1
            elif nb not in best_cost and nb not in order:
                best_cost[nb] = new_cost
                counter += 1
            else:
                continue
            heuristic = manhattan(n, nb, goal) if strategy == "astar" and goal is not None else 0
            heapq.heappush(heap, (new_cost + heuristic, counter, nb))
    return order


class SearchAgent(Agent):
    name = "SEARCH"

    def __init__(self, config, tables, rng) -> None:
        super().__init__(config, tables, rng)
        self.strategy = config.effective_method or "astar"
        self.cursor = 0
        self.anchor: tuple[int, ...] | None = None
        self.shot_cells: set[int] = set()
        self._order: list[int] = []
        self._pos = 0

    @property
    def status_text(self) -> str:
        target = "last contact" if self.anchor else "no contact yet"
        return (
            f"Search strategy: {self.strategy.upper()} · target: {target} · "
            f"cells searched: {len(self.shot_cells)}"
        )

    def _goal(self) -> int | None:
        return int(self.anchor[0]) if self.anchor else None

    def _rebuild_order(self) -> None:
        self._order = search_order(
            self.tables.n, self.cursor, self.strategy, goal=self._goal()
        )
        self._pos = 0

    def choose_salvo(self) -> list[int]:
        if not self._order:
            self._rebuild_order()
        chosen: list[int] = []
        scans = 0
        while len(chosen) < self.config.k:
            while self._pos < len(self._order) and self._order[self._pos] in self.shot_cells:
                self._pos += 1
            if self._pos >= len(self._order):
                scans += 1
                if scans > 1:
                    break
                self._rebuild_order()
                continue
            cell = self._order[self._pos]
            self._pos += 1
            chosen.append(cell)
            self.shot_cells.add(cell)
        # Late in a long game every cell may already have been searched.  The
        # game still needs exactly k distinct cells, so fill with random cells.
        if len(chosen) < self.config.k:
            remaining = [c for c in range(self.tables.num_cells) if c not in chosen]
            need = self.config.k - len(chosen)
            if need > len(remaining):
                # Board smaller than k is rejected by Config; this only guards
                # against duplicate fills of already chosen cells.
                remaining = list(range(self.tables.num_cells))
                remaining = [c for c in remaining if c not in chosen]
            extra = self.rng.choice(len(remaining), min(need, len(remaining)), replace=False)
            for index in extra:
                chosen.append(int(remaining[int(index)]))
        self.cursor = chosen[-1]
        return chosen

    def observe(self, obs: Observation) -> None:
        new_anchor: tuple[int, ...] | None = None
        if obs.reveal is not None:
            new_anchor = tuple(revealed_cells(self.tables, obs.reveal))
        else:
            hits, _misses = hit_miss_cells(obs)
            if hits:
                new_anchor = tuple(hits)
        if new_anchor is not None and new_anchor != self.anchor:
            self.anchor = new_anchor
            # Restart the search from the last fired cell toward the contact.
            self._rebuild_order()


__all__ = ["SearchAgent", "manhattan", "neighbours", "search_order"]
