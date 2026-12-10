"""What every wrapper's `compare` returns."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Verdict:
    """The wrapper's decision on one pair.  Truthy iff candidate1 ranks above
    candidate2, so `if compare(...)` reads naturally."""
    candidate1_wins: bool
    tiebreak: bool          # True if the auxiliaries couldn't separate the two,
                            # and the alphabetical tie-break decided

    def __bool__(self) -> bool:
        return self.candidate1_wins


def decide(score1, score2, candidate1: str, candidate2: str) -> Verdict:
    """Lower score ranks higher; equal scores are decided alphabetically."""
    if score1 != score2:
        return Verdict(score1 < score2, tiebreak=False)
    return Verdict(candidate1 < candidate2, tiebreak=True)
