"""Helpers shared by the experiments: naming algorithms, averaging over
rounds, and plotting."""

from __future__ import annotations

import functools
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trust_wrapper.algorithms import kwiksortwrapper
from trust_wrapper.oracles import beats_under


# ---------------------------------------------------------------- algorithms

# How each algorithm is shown in plots; unlisted ones fall back to their name.
LABELS = {
    "bordawrapper": "Borda wrapper",
    "kwiksortwrapper": "KwikSort wrapper",
}


def algo_name(algo) -> str:
    """An algorithm's id, from its module: trust_wrapper.algorithms.bordawrapper -> bordawrapper.
    Used in file names and log lines."""
    return algo.__name__.rsplit(".", 1)[-1]


def algo_label(algo) -> str:
    return LABELS.get(algo_name(algo), algo_name(algo))


def rank_by_compare(algo, oracle, candidates: list[str], prompt: str,
                    aux: list[str]) -> tuple[list[int], int]:
    """Best-first order of candidate indices from the wrapper's pairwise verdicts,
    and the number of pairs its alphabetical tie-break decided.  `compare` is
    called once per pair; its verdicts are consistent, so sorting by them is a ranking."""
    verdict = {}
    for i, j in itertools.combinations(range(len(candidates)), 2):
        verdict[i, j] = algo.compare(oracle, candidates[i], candidates[j], prompt, aux)
    before = lambda i, j: (-1 if verdict[i, j] else 1) if i < j else (1 if verdict[j, i] else -1)
    order = sorted(range(len(candidates)), key=functools.cmp_to_key(before))
    ties = sum(v.tiebreak for v in verdict.values())
    return order, ties


def _kwiksort_depth(oracle, prompt: str, aux: list[str]) -> dict[str, int]:
    tree = kwiksortwrapper.build_tree(beats_under(oracle, prompt), aux)
    return {"depth": kwiksortwrapper.tree_depth(tree)}


# Extra per-run diagnostics, beyond the ties every algorithm gets.
DIAGNOSTICS = {"kwiksortwrapper": _kwiksort_depth}


def diagnostics(algo, oracle, prompt: str, aux: list[str]) -> dict[str, int]:
    fn = DIAGNOSTICS.get(algo_name(algo))
    return fn(oracle, prompt, aux) if fn else {}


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
