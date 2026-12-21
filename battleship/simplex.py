"""A small pure-Python simplex solver used by the Linear Programming agent.

Two routines live here:

``simplex_max``
    Maximise ``c^T x`` subject to ``A x <= b`` and ``x >= 0`` (all ``b >= 0``).
``solve_zero_sum_game``
    Transform a two-player zero-sum payoff matrix into a small linear program
    and return the row player's maximin mixed strategy and the game value.

The simplex tableau is deliberately written in textbook form (one tableau,
pivot on the entering column with the most negative objective coefficient,
ratio test for the leaving row) so it is easy to follow in a viva.
"""

from __future__ import annotations

from typing import Sequence


def _pivot(T: list[list[float]], row: int, col: int, eps: float) -> None:
    """Gauss-Jordan pivot: divide ``row`` by the pivot and clear ``col``."""
    p = T[row][col]
    T[row] = [value / p for value in T[row]]
    width = len(T[0])
    for r in range(len(T)):
        if r == row:
            continue
        factor = T[r][col]
        if abs(factor) > eps:
            T[r] = [T[r][k] - factor * T[row][k] for k in range(width)]


def _run_simplex(
    T: list[list[float]],
    basis: list[int],
    allowed_columns: int,
    eps: float,
) -> float:
    """Run simplex on a canonical tableau; return the objective row RHS.

    The objective row is the last row of ``T`` and stores ``-c_j`` so an
    entering column has a negative coefficient.  The tableau must already be
    in canonical form (basic variable columns are unit vectors).
    """
    m = len(basis)
    while True:
        # Entering variable: first negative objective coefficient.
        enter = -1
        for col in range(allowed_columns):
            if T[m][col] < -eps:
                enter = col
                break
        if enter == -1:
            return T[m][-1]  # optimal

        # Leaving variable: minimum ratio test.
        leave = -1
        best_ratio = float("inf")
        for r in range(m):
            if T[r][enter] > eps:
                ratio = T[r][-1] / T[r][enter]
                if ratio < best_ratio - eps:
                    best_ratio = ratio
                    leave = r
        if leave == -1:
            raise ValueError("linear program is unbounded")
        _pivot(T, leave, enter, eps)
        basis[leave] = enter


def simplex_max(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    c: Sequence[float],
    eps: float = 1e-10,
) -> tuple[list[float], float]:
    """Solve a linear program in standard ``Ax <= b, x >= 0`` form."""
    m = len(A)
    n = len(c)
    if m == 0 or n == 0:
        return [0.0] * n, 0.0

    # Tableau: m constraint rows + 1 objective row; n decision + m slack columns.
    width = n + m + 1
    T = [[0.0] * width for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            T[i][j] = float(A[i][j])
        T[i][n + i] = 1.0  # slack variable
        T[i][-1] = float(b[i])
    for j in range(n):
        T[m][j] = -float(c[j])
    basis = [n + i for i in range(m)]

    value = _run_simplex(T, basis, n + m, eps)
    x = [0.0] * n
    for r in range(m):
        if basis[r] < n:
            x[basis[r]] = T[r][-1]
    return x, value


def _simplex_min_ge(
    A: Sequence[Sequence[float]],
    c: Sequence[float],
    eps: float = 1e-10,
) -> tuple[list[float], float]:
    """Minimise ``c^T x`` subject to ``A x >= 1`` and ``x >= 0`` (``A > 0``).

    Uses the two-phase simplex method: Phase I finds a feasible basis with
    artificial variables, Phase II optimises the real objective.  This is the
    exact LP produced by the row player's mixed-strategy problem.
    """
    m = len(A)  # constraints
    n = len(c)  # decision variables
    # Columns: x[0..n-1], surplus[0..n? m-1], artificial[n+m..n+2m-1]
    surplus_start = n
    art_start = n + m
    width = n + 2 * m + 1
    T = [[0.0] * width for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            T[i][j] = float(A[i][j])
        T[i][surplus_start + i] = -1.0
        T[i][art_start + i] = 1.0
        T[i][-1] = 1.0
    basis = [art_start + i for i in range(m)]

    # Phase I: maximise -sum(artificial).  Costs c_j: 0 for x/surplus, -1 for art.
    # Objective row stores -c_j, then is made canonical for the initial basis.
    for j in range(art_start, art_start + m):
        T[m][j] = 1.0
    for r in range(m):
        # Subtract the basic artificial row (its cost is -1 -> coefficient +1).
        for k in range(width):
            T[m][k] -= T[r][k]
    _run_simplex(T, basis, art_start, eps)  # only x and surplus may enter
    if abs(T[m][-1]) > 1e-7:
        raise ValueError("linear program is infeasible")

    # Phase II: maximise -c^T x (minimise c^T x).  Artificial columns may not
    # enter; any artificial still in the basis has value 0 and is pivoted out.
    T[m] = [0.0] * width
    for j in range(n):
        T[m][j] = float(c[j])  # -(-c_j) = c_j  (objective is maximise -c^T x)
    for j in range(n, art_start):
        T[m][j] = 0.0
    for r in range(m):
        b = basis[r]
        coeff = T[m][b]
        if abs(coeff) > eps:
            for k in range(width):
                T[m][k] -= coeff * T[r][k]
    # Pivot out any zero-valued artificial basic variable if possible.
    for r in range(m):
        if basis[r] >= art_start:
            for col in range(art_start):
                if abs(T[r][col]) > eps:
                    _pivot(T, r, col, eps)
                    basis[r] = col
                    break

    obj_value = _run_simplex(T, basis, art_start, eps)
    x = [0.0] * n
    for r in range(m):
        if basis[r] < n:
            x[basis[r]] = T[r][-1]
    # obj_value = max(-c^T x) = -min(c^T x)
    return x, -obj_value


def solve_zero_sum_game(payoff: Sequence[Sequence[float]]) -> tuple[list[float], float]:
    """Return ``(row_strategy, value)`` for a two-player zero-sum matrix game.

    ``payoff[i][j]`` is the row player's payoff when row action ``i`` meets
    column action ``j``.  The row player maximises the minimum expected
    payoff (maximin strategy).  All payoffs are shifted by a constant so they
    are strictly positive, then the LP is solved with :func:`_simplex_min_ge`.
    """
    rows = len(payoff)
    cols = len(payoff[0])
    minimum = min(float(payoff[i][j]) for i in range(rows) for j in range(cols))
    shift = 1.0 - minimum  # every shifted payoff B[i][j] >= 1

    # Row player's LP:
    #   minimise sum_i x_i  subject to  sum_i B[i][j] x_i >= 1 for every column j
    # Then p_i = x_i / sum x, and value = 1 / sum x - shift.
    # Build A_ge with one row per column (constraint j), one column per row action.
    A_ge = [
        [float(payoff[i][j]) + shift for i in range(rows)]
        for j in range(cols)
    ]
    x, _optimal_objective = _simplex_min_ge(A_ge, [1.0] * rows)
    # Remove tiny floating-point negatives (e.g. -1e-16) from the tableau.
    x = [max(0.0, float(value)) if value > -1e-8 else 0.0 for value in x]
    total = sum(x)
    if total <= 0.0:
        return [1.0 / rows] * rows, minimum
    strategy = [value / total for value in x]
    value = 1.0 / total - shift
    return strategy, value


__all__ = ["simplex_max", "solve_zero_sum_game"]
