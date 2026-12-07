"""Win-count wrapper: rank candidates by how many of the L auxiliaries each one
beats (P > 0.5).  Ties go alphabetically.  No ranking of the auxiliaries needed.
"""

from __future__ import annotations

import pandas as pd

from common import LLMJudge, Ranking, beats

NAME = "win_count"
LABEL = "Win-count wrapper"
EXTRAS = ()


def prefetch_pairs(candidates: list[str], aux: list[str]) -> list[tuple[str, str]]:
    """Every candidate meets every auxiliary, so ask them all up front."""
    return [(c, a) for a in aux for c in candidates if c != a]


def rank(judge: LLMJudge, candidates: list[str], aux: list[str]) -> Ranking:
    wins = {c: sum(beats(judge, c, a) for a in aux) for c in candidates}
    order = sorted(range(len(candidates)), key=lambda v: (-wins[candidates[v]], candidates[v]))
    return Ranking(order)


def upper_bounds(optimal: pd.Series, L: pd.Series, n: int) -> dict[str, pd.Series]:
    total_pairs = n * (n - 1) // 2
    return {"hypothetical upper bound": 4 * optimal + 2 * total_pairs / (L + 2),
            "smallest upper bound": 4 * optimal + (n - 1)}
