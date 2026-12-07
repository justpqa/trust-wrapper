"""Judges and tournaments, trimmed from the course's judge_oracle.py.

A judge answers P(first is preferred) for an ordered pair.  A Tournament turns
a judge into an antisymmetric orientation of every pair of `items`, asking each
pair once with the lower-index item first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple


@dataclass
class PreferenceResult:
    p_first: float          # P(judge picks the FIRST-presented item)
    captured: float         # P("A") + P("B") under the model; should be ~1


class Judge:
    """Base class.  Subclasses implement `_query`.  Results are cached on the
    ORDERED pair, so a subclass decides how (or whether) the two orders relate."""

    def __init__(self) -> None:
        self.num_queries = 0
        self._cache: Dict[Tuple[str, str], PreferenceResult] = {}

    def _query(self, first: str, second: str) -> PreferenceResult:
        raise NotImplementedError

    def prefer(self, first: str, second: str) -> PreferenceResult:
        key = (first, second)
        if key not in self._cache:
            self._cache[key] = self._query(first, second)
            self.num_queries += 1
        return self._cache[key]


class Tournament:
    """Antisymmetric orientation on `items`, built lazily from a judge.
    `beats(i, j)` is True iff item i beats item j."""

    def __init__(self, judge: Judge, items: Sequence[str]) -> None:
        self.judge = judge
        self.items = list(items)
        self.n = len(self.items)
        self._edge: Dict[Tuple[int, int], bool] = {}

    def beats(self, i: int, j: int) -> bool:
        if i == j:
            raise ValueError("no self-loops in a tournament")
        if i > j:
            return not self.beats(j, i)
        if (i, j) not in self._edge:
            self._edge[(i, j)] = self.judge.prefer(self.items[i], self.items[j]).p_first > 0.5
        return self._edge[(i, j)]
