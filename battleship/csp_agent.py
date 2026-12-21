"""CSP agent (Week 10: Constraint Satisfaction, AC-3, MRV, LCV).

The ship placement is modelled as a small constraint satisfaction problem:

* Variables: ``H`` (head cell) and ``T`` (tail cell).
* Domains: all board cells, minus cells observed as misses.
* Binary constraint: ``H`` and ``T`` must be adjacent and the pair must cover
  every cell observed as a hit in the latest salvo.

The agent solves the CSP in three clear steps:

1. **AC-3** removes domain values that have no support in the other domain.
2. **Backtracking with dynamic ordering** finds all consistent placements:
   MRV (minimum remaining values) picks the variable with the smallest domain,
   and LCV (least constraining value) tries values that leave the most
   options for the other variable.
3. Cells are scored by how many consistent placements contain them; the
   highest-support cells are fired at.
"""

from __future__ import annotations

from .agent_base import Agent, hit_miss_cells
from .game import Observation


def _neighbours(n: int, cell: int) -> list[int]:
    row, col = divmod(cell, n)
    out: list[int] = []
    if row > 0:
        out.append(cell - n)
    if col > 0:
        out.append(cell - 1)
    if col < n - 1:
        out.append(cell + 1)
    if row < n - 1:
        out.append(cell + n)
    return out


class CSPAgent(Agent):
    name = "CSP"

    def __init__(self, config, tables, rng) -> None:
        super().__init__(config, tables, rng)
        self.hit_cells: list[int] = []
        self.miss_cells: list[int] = []
        self.last_solutions: list[tuple[int, int]] = []
        self.arcs_revised = 0
        self.backtracks = 0

    @property
    def status_text(self) -> str:
        return (
            f"CSP: AC-3 revised {self.arcs_revised} values · "
            f"{len(self.last_solutions)} consistent placements · "
            f"backtracks {self.backtracks}"
        )

    def _compatible(self, head: int, tail: int) -> bool:
        # Adjacency constraint (head and tail differ by one orthogonal step).
        if tail not in _neighbours(self.tables.n, head):
            return False
        # Every hit cell must be covered by the pair.
        return all(c == head or c == tail for c in self.hit_cells)

    def _revise(self, domains: dict[str, set[int]], x: str, y: str) -> bool:
        """AC-3 REVISE: drop values of ``x`` with no compatible value in ``y``.

        ``H`` and ``T`` must be adjacent, so only the (at most four) grid
        neighbours of a value can support it.  Checking those instead of the
        whole other domain is the same arc-consistency rule, just faster.
        """
        removed = False
        for value in list(domains[x]):
            neighbours = [
                nb for nb in _neighbours(self.tables.n, value)
                if nb in domains[y]
            ]
            if x == "H":
                supported = any(self._compatible(value, other) for other in neighbours)
            else:
                supported = any(self._compatible(other, value) for other in neighbours)
            if not supported:
                domains[x].remove(value)
                removed = True
                self.arcs_revised += 1
        return removed

    def _ac3(self, domains: dict[str, set[int]]) -> bool:
        queue = [("H", "T"), ("T", "H")]
        while queue:
            x, y = queue.pop(0)
            if self._revise(domains, x, y):
                if not domains[x]:
                    return False
                if (y, x) not in queue:
                    queue.append((y, x))
        return True

    def _compatible_in(self, value: int, var: str, other_dom: set[int]) -> list[int]:
        """Values in ``other_dom`` that are compatible with ``value``."""
        neighbours = [nb for nb in _neighbours(self.tables.n, value) if nb in other_dom]
        if var == "H":
            return [tail for tail in neighbours if self._compatible(value, tail)]
        return [head for head in neighbours if self._compatible(head, value)]

    def _all_solutions(self, domain_h: set[int], domain_t: set[int]) -> list[tuple[int, int]]:
        solutions: list[tuple[int, int]] = []
        self.backtracks = 0

        def backtrack(
            h_dom: set[int],
            t_dom: set[int],
            assigned: dict[str, int],
        ) -> None:
            if len(assigned) == 2:
                solutions.append((assigned["H"], assigned["T"]))
                return
            domains = {"H": h_dom, "T": t_dom}
            remaining = [v for v in ("H", "T") if v not in assigned]
            var = min(remaining, key=lambda v: len(domains[v]))  # MRV
            dom = domains[var]
            if len(assigned) == 1:
                # The other variable is already fixed: keep only values that
                # satisfy the adjacency + hit constraints with it.
                other_var = "T" if var == "H" else "H"
                other_val = assigned[other_var]
                candidates = [
                    value for value in dom
                    if (
                        self._compatible(other_val, value)
                        if var == "T"
                        else self._compatible(value, other_val)
                    )
                ]
                if not candidates:
                    self.backtracks += 1
                for value in sorted(candidates):
                    new_assigned = dict(assigned)
                    new_assigned[var] = value
                    solutions.append((new_assigned["H"], new_assigned["T"]))
                return

            other_var = "T" if var == "H" else "H"
            other_dom = domains[other_var]
            # LCV: try values that leave the most compatible options.
            ordered = sorted(
                dom,
                key=lambda v: (-len(self._compatible_in(v, var, other_dom)), v),
            )
            for value in ordered:
                new_other = set(self._compatible_in(value, var, other_dom))
                if not new_other:
                    self.backtracks += 1
                    continue
                if var == "H":
                    backtrack({value}, new_other, {"H": value})
                else:
                    backtrack(new_other, {value}, {"T": value})

        backtrack(set(domain_h), set(domain_t), {})
        return solutions

    def choose_salvo(self) -> list[int]:
        cells = self.tables.num_cells
        domains = {
            "H": set(range(cells)) - set(self.miss_cells),
            "T": set(range(cells)) - set(self.miss_cells),
        }
        self.arcs_revised = 0
        if not self._ac3(domains):
            # Constraints are stale (the ship moved); fall back to random cells.
            self.last_solutions = []
            return [int(c) for c in self.rng.choice(cells, self.config.k, replace=False)]
        solutions = self._all_solutions(domains["H"], domains["T"])
        self.last_solutions = solutions
        if not solutions:
            return [int(c) for c in self.rng.choice(cells, self.config.k, replace=False)]
        # Score every cell by how many consistent placements contain it.
        support = [0] * cells
        for head, tail in solutions:
            support[head] += 1
            support[tail] += 1
        # Pick k distinct cells with highest support (random ties).
        chosen: list[int] = []
        work = list(support)
        for _ in range(self.config.k):
            best = max(work)
            candidates = [c for c, value in enumerate(work) if value == best]
            pick = int(candidates[int(self.rng.integers(0, len(candidates)))])
            chosen.append(pick)
            work[pick] = -1
        return chosen

    def observe(self, obs: Observation) -> None:
        # Use the latest salvo as the current set of CSP constraints.
        self.hit_cells, self.miss_cells = hit_miss_cells(obs)
        if obs.reveal is not None:
            head = int(self.tables.head_cell[obs.reveal])
            tail = int(self.tables.tail_cell[obs.reveal])
            self.hit_cells = [head, tail]
            self.miss_cells = []


__all__ = ["CSPAgent"]
