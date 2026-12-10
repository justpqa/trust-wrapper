"""Scoring a ranking against the full tournament of pairwise verdicts, and the
exact optimum (min feedback arc set) any ranking can reach."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .oracles import Oracle, beats


def beats_matrix(oracle: Oracle, prompt: str, items: list[str]) -> list[list[bool]]:
    """B[i][j] = True iff items[i] beats items[j]; every pair asked once, lower index first."""
    n = len(items)
    B = [[False] * n for _ in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        B[i][j] = beats(oracle, prompt, items[i], items[j])
        B[j][i] = not B[i][j]
    return B


def back_arcs(B: list[list[bool]], order: list[int]) -> int:
    """Verdicts a best-first `order` overturns (a lower item beats a higher one)."""
    return sum(B[order[b]][order[a]] for a, b in itertools.combinations(range(len(order)), 2))


def optimum_changes(B: list[list[bool]]) -> int:
    """Fewest verdicts any ranking must overturn (min feedback arc set), exactly.

    y_ij = 1 if i is ranked above j (i < j).  Overturned verdicts =
    sum of (1 - y_ij) where i beats j, plus y_ij where j beats i.  For every
    triple, 0 <= y_ij + y_jk - y_ik <= 1 forbids cycles, so y is a ranking.
    Solved exactly by SciPy's HiGHS solver."""
    n = len(B)
    if n < 2:
        return 0
    idx = {pr: k for k, pr in enumerate(itertools.combinations(range(n), 2))}
    c = np.array([-1.0 if B[i][j] else 1.0 for (i, j) in idx])
    triples = list(itertools.combinations(range(n), 3))
    cons = []
    if triples:
        A = lil_matrix((len(triples), len(idx)))
        for r, (i, j, k) in enumerate(triples):
            A[r, idx[(i, j)]], A[r, idx[(j, k)]], A[r, idx[(i, k)]] = 1, 1, -1
        cons = [LinearConstraint(A.tocsr(), 0, 1)]
    res = milp(c, constraints=cons, integrality=np.ones(len(idx)), bounds=Bounds(0, 1))
    above = [0] * n
    for (i, j), y in zip(idx, np.round(res.x)):
        above[i if y else j] += 1
    return back_arcs(B, sorted(range(n), key=lambda v: -above[v]))
