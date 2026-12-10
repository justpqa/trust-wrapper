"""KwikSort wrapper over auxiliary opponents.

Build a KwikSort tree on the L auxiliaries: pick a random auxiliary as pivot,
split the rest into those that beat the pivot (left / better) and those that
lose to it (right / worse), and recurse on both sides.  The tree's leaves are
ordered gaps between auxiliaries, best to worst.

Each of the two candidates descends the tree (left if it beats the node's
pivot, else right).  The first step where their paths differ decides: left is
better.  Candidates that reach the same leaf are decided alphabetically.

The pivots are taken in the order `aux` is given: the first auxiliary of each
group is its pivot.  Pass the auxiliaries in uniformly random order (rng.sample
already does) to get uniformly random pivots.

The comparisons needed are adaptive (a candidate only meets the pivots on its
path), so nothing is fetched up front; they are asked lazily.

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

from dataclasses import dataclass

from ..oracles import Better, Oracle, beats_under
from .verdict import Verdict, decide


@dataclass
class Node:
    """Internal node.  `left` holds auxiliaries that beat `pivot` (better),
    `right` those that lost to it (worse).  A child of None is a leaf."""
    pivot: str
    left: "Node | None"
    right: "Node | None"


def build_tree(better: Better, aux: list[str]) -> Node | None:
    if not aux:
        return None
    pivot, rest = aux[0], aux[1:]
    left = [a for a in rest if better(a, pivot)]
    right = [a for a in rest if not better(a, pivot)]
    return Node(pivot, build_tree(better, left), build_tree(better, right))


def descend(better: Better, tree: Node | None, c: str) -> tuple[int, ...]:
    """Path of `c` down the tree: 0 = went left (beat the pivot), 1 = right.
    Comparing two paths lexicographically gives their order: the first
    differing step is where they split, and left (0) is better."""
    path = []
    while tree is not None:
        went_left = better(c, tree.pivot)
        path.append(0 if went_left else 1)
        tree = tree.left if went_left else tree.right
    return tuple(path)


def tree_depth(tree: Node | None) -> int:
    return 0 if tree is None else 1 + max(tree_depth(tree.left), tree_depth(tree.right))


def compare(oracle: Oracle, candidate1: str, candidate2: str, prompt: str, aux: list[str]) -> Verdict:
    better = beats_under(oracle, prompt)
    tree = build_tree(better, aux)
    return decide(descend(better, tree, candidate1), descend(better, tree, candidate2),
                  candidate1, candidate2)


def prefetch_pairs(candidates: list[str], aux: list[str]) -> list[tuple[str, str]]:
    return []


def upper_bounds(optimal, L, n: int) -> dict:
    """Theoretical bounds on the gap, by name.  `optimal` and `L` may be numbers
    or arrays (numpy, pandas) of the same shape; the bounds come back in kind."""
    total_pairs = n * (n - 1) // 2
    return {"hypothetical upper bound": 2 * optimal + 2 * total_pairs / (L + 2),
            "smallest upper bound": 2 * optimal + (n - 1)}
