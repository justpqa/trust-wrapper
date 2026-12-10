"""Borda wrapper: of two candidates, the one that beats more of the L
auxiliaries (P > 0.5) ranks higher; equal win counts are decided
alphabetically.  No ranking of the auxiliaries is needed.

Reusable on any task: give it an oracle, the two candidates, the ranking prompt
(a template with {first} / {second}, see oracles/base.py) and the auxiliaries.

    compare(oracle, candidate1, candidate2, prompt, aux) -> Verdict
        truthy iff candidate1 ranks above candidate2; `.tiebreak` says whether
        the alphabetical tie-break decided it (see verdict.py)

The verdict on a pair depends only on that pair and the auxiliaries, so for a
fixed `aux` the verdicts over many candidates are consistent: they form one
ranking.  Keep `aux` (and its order) the same across calls.  Each call
recomputes from the oracle, so use an oracle that caches (LLMOracle does).
"""

from __future__ import annotations

from ..oracles import Oracle, beats_under
from .verdict import Verdict, decide


def compare(oracle: Oracle, candidate1: str, candidate2: str, prompt: str, aux: list[str]) -> Verdict:
    better = beats_under(oracle, prompt)
    wins1 = sum(better(candidate1, a) for a in aux)
    wins2 = sum(better(candidate2, a) for a in aux)
    return decide(-wins1, -wins2, candidate1, candidate2)


def prefetch_pairs(candidates: list[str], aux: list[str]) -> list[tuple[str, str]]:
    """Every candidate meets every auxiliary, so ask them all up front."""
    return [(c, a) for a in aux for c in candidates if c != a]


def upper_bounds(optimal, L, n: int) -> dict:
    """Theoretical bounds on the gap, by name.  `optimal` and `L` may be numbers
    or arrays (numpy, pandas) of the same shape; the bounds come back in kind."""
    total_pairs = n * (n - 1) // 2
    return {"hypothetical upper bound": 4 * optimal + 2 * total_pairs / (L + 2),
            "smallest upper bound": 4 * optimal + (n - 1)}
