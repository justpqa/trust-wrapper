"""Shared pieces for the wrapper-hypothesis experiments: the LLM judge, the
exact optimum (min feedback arc set), and the plotting helper.

The judge asks the LLM ONCE per unordered pair.  The pair is always presented
in alphabetical order (A = alphabetically first), and the reverse comparison is
read as 1 - P.  This keeps every comparison consistent (a tournament) at the
cost of baking the model's position bias into each pair.
Answers are cached in memory only (nothing is written to disk).
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from judge_oracle import Judge, PreferenceResult, Tournament
from oracle import Config, Oracle

QUESTION = "Which city would you prefer to stay in?"
COMPARISON_PROMPT = (
    "Answer the question with a single letter, A or B. Do not explain.\n\n"
    f"Question: {QUESTION}\n\n"
    "A: {first}\n"
    "B: {second}\n\n"
    "Answer:"
)
MODEL = "gemma3:4b"
MIN_CAPTURED = 0.2      # if P(A) + P(B) is below this, the answer defaults to A

# Candidates and auxiliaries are both drawn from this list.
ALL_POOL = [c for c in (Path(__file__).resolve().parent / "city_pool.txt").read_text().splitlines() if c]


def prompt_for(first: str, second: str) -> str:
    return COMPARISON_PROMPT.replace("{first}", first).replace("{second}", second)


class Ranking(NamedTuple):
    """What an algorithm returns: a best-first order of candidate indices, plus
    any extra per-run diagnostics (e.g. tree depth)."""
    order: list[int]
    extras: dict[str, int] = {}


# ------------------------------------------------------------------ LLM judge

class LLM:
    """P(the model answers A) for a prompt, from its next-token distribution,
    remembered for this run only."""

    def __init__(self, config: Config) -> None:
        self.oracle = Oracle(config)
        self.cache: dict[str, float] = {}
        self.calls = 0          # requests actually sent to the model
        self.defaulted = 0      # calls where P(A) + P(B) < MIN_CAPTURED

    def p_a(self, prompt: str) -> float:
        if prompt not in self.cache:
            dist = self.oracle.next_token_distribution(prompt)
            pa = sum(p for tok, p in dist if tok.strip().lower() == "a")
            pb = sum(p for tok, p in dist if tok.strip().lower() == "b")
            if pa + pb < MIN_CAPTURED:
                self.defaulted += 1
                self.cache[prompt] = 1.0
            else:
                self.cache[prompt] = pa / (pa + pb)
            self.calls += 1
        return self.cache[prompt]

    def fetch_pairs(self, pairs: list[tuple[str, str]]) -> None:
        """Ask every distinct pair (once, in canonical order) up front, with progress and ETA."""
        prompts = [prompt_for(*sorted(pair)) for pair in pairs]
        todo = [p for p in dict.fromkeys(prompts) if p not in self.cache]
        print(f"  {len(todo)} LLM calls ({len(prompts) - len(todo)} cached or repeated)")
        start = time.time()
        for i, p in enumerate(todo, 1):
            self.p_a(p)
            if i % 10 == 0 or i == len(todo):
                elapsed = time.time() - start
                eta = elapsed / i * (len(todo) - i)
                print(f"\r  {i}/{len(todo)}  {elapsed / 60:.1f} min elapsed, "
                      f"~{eta / 60:.1f} min left ", end="", flush=True)
        print()


class LLMJudge(Judge):
    """P(first > second) from one LLM call: the pair is shown in alphabetical
    order, and the answer is flipped when `first` is the second-shown item."""

    def __init__(self, llm: LLM) -> None:
        super().__init__()
        self.llm = llm

    def _query(self, first: str, second: str) -> PreferenceResult:
        a, b = sorted((first, second))
        p = self.llm.p_a(prompt_for(a, b))
        return PreferenceResult(p_first=p if first == a else 1 - p, captured=1.0)


def beats(judge: LLMJudge, x: str, y: str) -> bool:
    """True iff the judge prefers x to y.  An item never beats itself (this
    happens when a candidate is also drawn as an auxiliary); no LLM call is made."""
    if x == y:
        return False
    return judge.prefer(x, y).p_first > 0.5


# ------------------------------------------------------------ exact optimum

def beats_matrix(T: Tournament) -> list[list[bool]]:
    B = [[False] * T.n for _ in range(T.n)]
    for i, j in itertools.combinations(range(T.n), 2):
        B[i][j] = T.beats(i, j)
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


# --------------------------------------------------------------------- stats

def run_mean(df: pd.DataFrame, prefix: str) -> pd.Series:
    """Mean over rounds of the columns <prefix>_1, <prefix>_2, ..., ignoring inf.
    (ratio_gap is inf when a round's optimum is 0, since it divides by it.)"""
    cols = df.filter(regex=rf"^{prefix}_\d+$")
    n_inf = np.isinf(cols).sum().sum()
    if n_inf:
        print(f"{prefix}: ignoring {n_inf} inf value(s) in the mean")
    return cols.replace([np.inf, -np.inf], np.nan).mean(axis=1)


# ------------------------------------------------------------------ plotting

COLORS = ["#2a78d6", "#eb6834", "#2ca02c", "#9467bd"]


def _style(ax, title: str) -> None:
    ax.set_xlabel("Number of auxiliary candidates (L)")
    ax.set_ylabel("Additive gap (verdicts overturned above optimum)")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)


def plot_gap(df: pd.DataFrame, bounds: dict[str, pd.Series], label: str,
             title: str, path: Path) -> None:
    """One algorithm: mean gap vs L, spread across rounds, and its upper bounds."""
    per_round = df.filter(regex=r"^gap_\d+$")
    L = df["L"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(L, per_round.min(axis=1), per_round.max(axis=1),
                    color=COLORS[0], alpha=0.15, lw=0,
                    label=f"min-max over {per_round.shape[1]} rounds")
    for (name, values), color in zip(bounds.items(), COLORS[1:]):
        ax.plot(L, values, color=color, ls="--", lw=1.8, label=name)
    ax.plot(L, df["gap"], color=COLORS[0], lw=2.5, marker="o", ms=6, label=label)
    ax.set_xticks(L)
    _style(ax, title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {path}")


def plot_compare(dfs: dict[str, pd.DataFrame], title: str, path: Path) -> None:
    """All algorithms on one axis: mean gap vs L."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for (label, df), color in zip(dfs.items(), COLORS):
        ax.plot(df["L"], df["gap"], color=color, lw=2.5, marker="o", ms=6, label=label)
    ax.set_xticks(next(iter(dfs.values()))["L"])
    _style(ax, title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {path}")
