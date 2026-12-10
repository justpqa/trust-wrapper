"""An oracle backed by a language model's next-token distribution.

The model is asked ONCE per unordered pair.  The pair is always presented in
alphabetical order (A = alphabetically first), and the reverse comparison is
read as 1 - P.  This keeps every comparison consistent (a tournament) at the
cost of baking the model's position bias into each pair.
Answers are cached in memory only (nothing is written to disk), keyed on the
full prompt text, so one oracle can serve any number of ranking prompts.

A backend subclasses `LLMOracle` and implements `next_token_distribution`.
"""

from __future__ import annotations

import time
from abc import abstractmethod
from typing import Iterable

from .base import Oracle, prompt_for


class LLMOracle(Oracle):
    def __init__(self, min_captured: float = 0.2) -> None:
        self.min_captured = min_captured   # if P(A) + P(B) is below this, answer A
        self.cache: dict[str, float] = {}
        self.calls = 0                     # requests actually sent to the model
        self.defaulted = 0                 # calls where P(A) + P(B) < min_captured

    @abstractmethod
    def next_token_distribution(self, text: str) -> list[tuple[str, float]]:
        """(token, probability) pairs for the model's next token after `text`."""

    def p_a(self, text: str) -> float:
        """P(the model answers A | A or B) for a filled-in prompt."""
        if text not in self.cache:
            dist = self.next_token_distribution(text)
            pa = sum(p for tok, p in dist if tok.strip().lower() == "a")
            pb = sum(p for tok, p in dist if tok.strip().lower() == "b")
            if pa + pb < self.min_captured:
                self.defaulted += 1
                self.cache[text] = 1.0
            else:
                self.cache[text] = pa / (pa + pb)
            self.calls += 1
        return self.cache[text]

    def p_first(self, prompt: str, first: str, second: str) -> float:
        a, b = sorted((first, second))
        p = self.p_a(prompt_for(prompt, a, b))
        return p if first == a else 1 - p

    def prefetch(self, prompt: str, pairs: Iterable[tuple[str, str]]) -> None:
        """Ask every distinct pair once, in canonical order, with progress and ETA."""
        texts = [prompt_for(prompt, *sorted(pair)) for pair in pairs if pair[0] != pair[1]]
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        print(f"  {len(todo)} LLM calls ({len(texts) - len(todo)} cached or repeated)")
        start = time.time()
        for i, t in enumerate(todo, 1):
            self.p_a(t)
            if i % 10 == 0 or i == len(todo):
                elapsed = time.time() - start
                eta = elapsed / i * (len(todo) - i)
                print(f"\r  {i}/{len(todo)}  {elapsed / 60:.1f} min elapsed, "
                      f"~{eta / 60:.1f} min left ", end="", flush=True)
        print()
