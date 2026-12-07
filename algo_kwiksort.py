"""KwikSort-tree wrapper over auxiliary opponents.

Build a KwikSort tree on the L auxiliaries: pick a random auxiliary as pivot,
split the rest into those that beat the pivot (left / better) and those that
lose to it (right / worse), and recurse on both sides.  The tree's leaves are
ordered gaps between auxiliaries, best to worst.

Each candidate descends the tree (left if it beats the node's pivot, else
right).  Its path doesn't depend on who it is paired with, so sorting
candidates by (path, name) gives a consistent ranking; candidates that reach
the same leaf are tied and ordered alphabetically.

The random pivot comes from the draw itself: rng.sample returns the auxiliaries
in uniformly random order, so the first auxiliary of each group is a uniformly
random pivot.

The comparisons needed are adaptive (a candidate only meets the pivots on its
path), so nothing is fetched up front; they are asked lazily.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import pandas as pd

from common import LLMJudge, Ranking, beats

NAME = "kwiksort"
LABEL = "KwikSort wrapper"
EXTRAS = ("depth", "ties")      # diagnostics recorded in Ranking.extras


@dataclass
class Node:
    """Internal node.  `left` holds auxiliaries that beat `pivot` (better),
    `right` those that lost to it (worse).  A child of None is a leaf."""
    pivot: str
    left: "Node | None"
    right: "Node | None"


def build_tree(judge: LLMJudge, aux: list[str]) -> Node | None:
    if not aux:
        return None
    pivot, rest = aux[0], aux[1:]
    better = [a for a in rest if beats(judge, a, pivot)]
    worse = [a for a in rest if not beats(judge, a, pivot)]
    return Node(pivot, build_tree(judge, better), build_tree(judge, worse))


def descend(judge: LLMJudge, tree: Node | None, c: str) -> tuple[int, ...]:
    """Path of `c` down the tree: 0 = went left (beat the pivot), 1 = right.
    Comparing two paths lexicographically gives their order: the first
    differing step is where they split, and left (0) is better."""
    path = []
    while tree is not None:
        went_left = beats(judge, c, tree.pivot)
        path.append(0 if went_left else 1)
        tree = tree.left if went_left else tree.right
    return tuple(path)


def tree_depth(tree: Node | None) -> int:
    return 0 if tree is None else 1 + max(tree_depth(tree.left), tree_depth(tree.right))


def prefetch_pairs(candidates: list[str], aux: list[str]) -> list[tuple[str, str]]:
    return []


def rank(judge: LLMJudge, candidates: list[str], aux: list[str]) -> Ranking:
    tree = build_tree(judge, aux)
    path = {c: descend(judge, tree, c) for c in candidates}
    order = sorted(range(len(candidates)), key=lambda v: (path[candidates[v]], candidates[v]))
    ties = sum(path[a] == path[b] for a, b in itertools.combinations(candidates, 2))
    return Ranking(order, {"depth": tree_depth(tree), "ties": ties})


def upper_bounds(optimal: pd.Series, L: pd.Series, n: int) -> dict[str, pd.Series]:
    total_pairs = n * (n - 1) // 2
    return {"hypothetical upper bound": 2 * optimal + 2 * total_pairs / (L + 2),
            "smallest upper bound": 2 * optimal + (n - 1)}
