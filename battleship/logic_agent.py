"""Logic agent (Week 12: Propositional and First-Order Logic).

The board description is encoded as a small **propositional knowledge base in
CNF**:

* One Boolean variable ``P_e`` for every possible 2-cell ship *placement* ``e``
  (an adjacent pair of cells).  ``P_e = True`` means "the ship occupies pair
  ``e``".  In First-Order Logic this is the predicate
  ``Placement(head, tail)`` with the axiom ``Adjacent(head, tail)``.
* **Observation clauses:** a missed cell removes every placement containing
  it (unit clause ``~P_e``); a hit keeps only placements that cover every
  hit cell (units for the rest).
* **Domain clause:** at least one placement must be true.

The agent asks two logical questions for each cell using a small DPLL SAT
solver (unit propagation + backtracking):

``possible``   is the KB satisfiable with a placement covering this cell?
``entailed``   is the KB *unsatisfiable* if no covering placement is true?

Entailed cells are fired at first, then cells shared by the most remaining
placements.  This is exactly the logic-agent idea: knowledge base +
entailment + query.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .agent_base import Agent, hit_miss_cells, revealed_cells, top_k_cells
from .game import Observation


# ---------------------------------------------------------------------------
# Small readable DPLL SAT solver (propositional logic)
# ---------------------------------------------------------------------------
def _simplify_clauses(
    clauses: Sequence[tuple[int, ...]],
    assignment: dict[int, bool],
) -> tuple[bool, list[tuple[int, ...]], dict[int, bool]]:
    """Unit propagation; return ``(ok, residual_clauses, assignment)``."""
    assigned = dict(assignment)
    current = [tuple(clause) for clause in clauses]
    while True:
        residual: list[tuple[int, ...]] = []
        units: list[int] = []
        changed = False
        for clause in current:
            new_clause: list[int] = []
            satisfied = False
            for lit in clause:
                value = assigned.get(abs(lit))
                if value is None:
                    new_clause.append(lit)
                elif (lit > 0) == value:  # the literal is true in this clause
                    satisfied = True
                    break
            if satisfied:
                continue
            if not new_clause:
                return False, [], assigned  # empty clause -> contradiction
            if len(new_clause) == 1:
                units.append(new_clause[0])
            else:
                residual.append(tuple(new_clause))
        for lit in units:
            var = abs(lit)
            wanted = lit > 0
            old = assigned.get(var)
            if old is None:
                assigned[var] = wanted
                changed = True
            elif old != wanted:
                return False, [], assigned
        current = residual
        if not changed:
            return True, current, assigned


def dpll_sat(
    clauses: Sequence[tuple[int, ...]],
    assumptions: dict[int, bool] | None = None,
) -> bool:
    """Return ``True`` iff the CNF formula is satisfiable.

    Textbook DPLL: unit propagation, then branch on a literal from the
    shortest remaining clause and try both truth values.
    """
    assignment = dict(assumptions or {})
    ok, residual, assigned = _simplify_clauses(clauses, assignment)
    if not ok:
        return False
    if not residual:
        return True
    # Fast model check: if every clause still has a negative literal, setting
    # all remaining variables to False satisfies the formula immediately.
    if all(any(lit < 0 for lit in clause) for clause in residual):
        return True
    # Branch on the first literal of the shortest clause.
    first_lit = min(residual, key=len)[0]
    for value in (first_lit > 0, first_lit < 0):
        trial = dict(assigned)
        trial[abs(first_lit)] = value
        if dpll_sat(residual, trial):
            return True
    return False


# ---------------------------------------------------------------------------
# Logic agent
# ---------------------------------------------------------------------------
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


class LogicAgent(Agent):
    name = "LOGIC"

    def __init__(self, config, tables, rng) -> None:
        super().__init__(config, tables, rng)
        self.n = tables.n
        self.num_cells = tables.num_cells
        # Propositional variables: one per adjacent pair (placement).
        self.placements: list[tuple[int, int]] = []
        for cell in range(self.num_cells):
            for nb in _neighbours(self.n, cell):
                if cell < nb:  # store each pair once (undirected)
                    self.placements.append((cell, nb))
        self.hit_cells: list[int] = []
        self.miss_cells: list[int] = []
        self.shot_cells: set[int] = set()
        self.last_num_clauses = 0
        self.last_models_checked = 0
        self.last_entailed: list[int] = []
        self.last_possible: list[int] = []

    @staticmethod
    def _var(placement_index: int) -> int:
        return placement_index + 1

    def _knowledge_base(
        self, hits: Sequence[int], misses: Sequence[int]
    ) -> tuple[list[tuple[int, ...]], list[int]]:
        """Build CNF clauses for the current facts; also return allowed vars."""
        hit_set = set(hits)
        miss_set = set(misses)
        clauses: list[tuple[int, ...]] = []
        allowed: list[int] = []
        for index, (a, b) in enumerate(self.placements):
            var = self._var(index)
            # A placement is ruled out by a miss on either cell, or by a hit
            # that it fails to cover (all current hits must lie on the ship).
            ruled_out = a in miss_set or b in miss_set
            if not ruled_out and hit_set and not hit_set.issubset({a, b}):
                ruled_out = True
            if ruled_out:
                clauses.append((-var,))  # fact: this placement is false
            else:
                allowed.append(var)
        if allowed:
            clauses.append(tuple(allowed))  # at least one placement holds
        return clauses, allowed

    def _supported_cells(self, allowed: Sequence[int]) -> dict[int, int]:
        """Map each cell to how many allowed placements cover it."""
        support: dict[int, int] = {}
        for var in allowed:
            a, b = self.placements[var - 1]
            support[a] = support.get(a, 0) + 1
            support[b] = support.get(b, 0) + 1
        return support

    @property
    def status_text(self) -> str:
        return (
            f"Propositional KB · {self.last_num_clauses} clauses · "
            f"{len(self.last_entailed)} entailed cells · "
            f"{len(self.last_possible)} possible cells"
        )

    def choose_salvo(self) -> list[int]:
        clauses, allowed = self._knowledge_base(self.hit_cells, self.miss_cells)
        if not allowed:
            # Stale / inconsistent facts (the ship moved): forget observations.
            self.hit_cells = []
            self.miss_cells = []
            clauses, allowed = self._knowledge_base([], [])

        self.last_num_clauses = len(clauses)
        self.last_models_checked = 0
        ok, residual, base_assigned = _simplify_clauses(clauses, {})
        if not ok:  # pragma: no cover - guarded by the allowed check above
            residual = [tuple(allowed)]
            base_assigned = {}

        def consistent(extra: dict[int, bool]) -> bool:
            """Is the simplified KB satisfiable with these extra assumptions?"""
            for var, value in extra.items():
                if var in base_assigned and base_assigned[var] != value:
                    return False
            return dpll_sat(residual, {**base_assigned, **extra})

        support = self._supported_cells(allowed)
        possible: list[int] = []
        entailed: list[int] = []
        for cell in range(self.num_cells):
            covering = [
                var for var in allowed
                if cell in self.placements[var - 1]
            ]
            if not covering:
                continue
            # Query 1: is there a satisfying placement covering this cell?
            self.last_models_checked += 1
            if not consistent({covering[0]: True}):
                continue
            possible.append(cell)
            # Query 2: is ~(cell occupied) unsatisfiable (i.e. cell entailed)?
            self.last_models_checked += 1
            if not consistent({var: False for var in covering}):
                entailed.append(cell)

        self.last_possible = possible
        self.last_entailed = entailed
        entailed_set = set(entailed)

        # Score cells: entailed > possible > impossible; prefer more supporting
        # placements and cells not already shot.
        scores = [1.0] * self.num_cells
        for cell in possible:
            base = 1000.0 if cell in entailed_set else 100.0
            scores[cell] = base + float(support.get(cell, 0))
        for cell in self.shot_cells:
            scores[cell] -= 0.5

        chosen = top_k_cells(
            np.asarray(scores, dtype=float), self.config.k, self.rng
        )
        self.shot_cells.update(chosen)
        return chosen

    def observe(self, obs: Observation) -> None:
        hits, misses = hit_miss_cells(obs)
        if obs.reveal is not None:
            cells = revealed_cells(self.tables, obs.reveal)
            self.hit_cells = sorted(cells)
            self.miss_cells = [c for c in range(self.num_cells) if c not in cells]
        else:
            self.hit_cells = hits
            self.miss_cells = misses


__all__ = ["LogicAgent", "dpll_sat"]
