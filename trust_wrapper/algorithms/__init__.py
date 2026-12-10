"""Wrapper algorithms.  Each module exposes the same interface:

    compare(oracle, candidate1, candidate2, prompt, aux) -> Verdict (truthy iff candidate1 ranks above)
    prefetch_pairs(candidates, aux)                      -> pairs worth asking up front
    upper_bounds(optimal, L, n)                          -> theoretical bounds on the gap

An algorithm is identified by its module name (e.g. "bordawrapper").
"""

from . import bordawrapper, kwiksortwrapper
from .verdict import Verdict

ALL = [bordawrapper, kwiksortwrapper]

__all__ = ["ALL", "Verdict", "bordawrapper", "kwiksortwrapper"]
