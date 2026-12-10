"""The oracle interface: the only thing the wrapper algorithms need.

An oracle answers P(first is preferred to second) under a ranking prompt.  A
ranking prompt is a template with the placeholders {first} and {second}, e.g.

    "Which city would you prefer to stay in?\nA: {first}\nB: {second}\nAnswer:"

To plug in a new oracle, subclass `Oracle` and implement `p_first`.  For a
language model that is read through its next-token distribution, subclass
`LLMOracle` (llm.py) instead and implement only `next_token_distribution`.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Callable, Iterable

Better = Callable[[str, str], bool]     # better(x, y): is x preferred to y?


def prompt_for(prompt: str, first: str, second: str) -> str:
    """Fill the ranking prompt's {first} / {second} placeholders in one pass,
    so braces inside a candidate's own text are left alone."""
    return re.sub(r"\{(first|second)\}",
                  lambda m: first if m.group(1) == "first" else second, prompt)


class Oracle(ABC):
    @abstractmethod
    def p_first(self, prompt: str, first: str, second: str) -> float:
        """P(`first` is preferred to `second`) under the ranking `prompt`."""

    def prefetch(self, prompt: str, pairs: Iterable[tuple[str, str]]) -> None:
        """Answer `pairs` up front, e.g. to batch requests or show progress.
        The default asks them one by one; oracles that cache can do better."""
        for a, b in pairs:
            if a != b:
                self.p_first(prompt, a, b)


def beats(oracle: Oracle, prompt: str, x: str, y: str) -> bool:
    """True iff the oracle prefers x to y.  An item never beats itself (this
    happens when a candidate is also drawn as an auxiliary); the oracle is not asked."""
    if x == y:
        return False
    return oracle.p_first(prompt, x, y) > 0.5


def beats_under(oracle: Oracle, prompt: str) -> Better:
    """`beats` with the oracle and ranking prompt fixed: better(x, y)."""
    return lambda x, y: beats(oracle, prompt, x, y)
