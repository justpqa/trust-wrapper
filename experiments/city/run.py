"""Run every wrapper algorithm on 10 and 20 candidates, with L = 2, 4, ..., n-2
auxiliaries, and plot the results.

For each candidate-set size and each round:
  1. draw a fresh set of candidates, and N_REDRAWS auxiliary draws for every L;
  2. ask the oracle all C(n,2) candidate pairs -> tournament T0, and compute exactly the
     fewest verdicts any ranking must overturn (the optimum);
  3. run every algorithm on the SAME candidates and auxiliary draws (so they are
     directly comparable and share the oracle's cached answers), recording how many of
     T0's verdicts its ranking overturns beyond the optimum (the gap).

Outputs go to experiments/city/results/:  <algo>_<n>.csv, <algo>_<n>_gap.png (one per algorithm
and size) and compare_<n>.png (all algorithms together).

Run from the repo root with:   python -m experiments.city.run
Replot only (from the saved CSVs):   python -m experiments.city.run --plot-only
"""

from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

import pandas as pd

from experiments.common import (algo_label, algo_name, diagnostics, plot_compare, plot_gap,
                                rank_by_compare, run_mean)
from trust_wrapper import algorithms
from trust_wrapper.evaluation import back_arcs, beats_matrix, optimum_changes
from trust_wrapper.oracles.ollama import OllamaOracle

HERE = Path(__file__).resolve().parent

# The ranking prompt for this task; {first} / {second} are filled with two cities.
PROMPT = (
    "Answer the question with a single letter, A or B. Do not explain.\n\n"
    "Question: Which city would you prefer to stay in?\n\n"
    "A: {first}\n"
    "B: {second}\n\n"
    "Answer:"
)
# Candidates and auxiliaries are both drawn from this list.
ALL_POOL = [c for c in (HERE / "city_pool.txt").read_text().splitlines() if c]

MODEL = "gemma3:4b"

ALGOS = algorithms.ALL
CANDIDATE_SIZES = [10, 20]
L_STEP = 2
N_ROUNDS = 5             # rounds, each with its own set of candidates
N_REDRAWS = 5            # auxiliary redraws per round (averaged at each L)
SEED = None              # set an int to reproduce the random draws
OUT_DIR = HERE / "results"


def csv_path(algo, n: int) -> Path:
    return OUT_DIR / f"{algo_name(algo)}_{n}.csv"


def run_size(n: int) -> None:
    """Run all algorithms for `n` candidates and save one CSV per algorithm."""
    Ls = list(range(L_STEP, n - 2 + 1, L_STEP))
    total_pairs = n * (n - 1) // 2
    dfs = {algo_name(algo): pd.DataFrame({"L": Ls}) for algo in ALGOS}
    extra_keys = {}                               # algorithm -> its diagnostics + "ties"
    rng = random.Random(SEED)

    for rnd in range(1, N_ROUNDS + 1):
        print(f"===== n={n}, round {rnd}/{N_ROUNDS}")
        candidates = rng.sample(ALL_POOL, n)
        # Auxiliaries are drawn from the whole pool, independently of the
        # candidates, so a candidate may also appear among the auxiliaries.
        draws = [{L: rng.sample(ALL_POOL, L) for L in Ls} for _ in range(N_REDRAWS)]

        pairs = list(itertools.combinations(candidates, 2))
        for algo in ALGOS:
            pairs += [p for draw in draws for L in Ls for p in algo.prefetch_pairs(candidates, draw[L])]
        oracle = OllamaOracle(MODEL)      # fresh per round: its cache is per round
        oracle.prefetch(PROMPT, pairs)

        B0 = beats_matrix(oracle, PROMPT, candidates)
        optimum = optimum_changes(B0)
        print(f"  min changes to a consistent ranking: {optimum}")

        for algo in ALGOS:
            name = algo_name(algo)
            df = dfs[name]
            redraw_gaps = []                      # redraw_gaps[d][i] = gap at Ls[i]
            redraw_extras = []                    # same shape, dict of diagnostics + ties
            for d, draw in enumerate(draws, 1):
                gaps, extras = [], []
                for L in Ls:
                    order, ties = rank_by_compare(algo, oracle, candidates, PROMPT, draw[L])
                    gaps.append(back_arcs(B0, order) - optimum)
                    extras.append({**diagnostics(algo, oracle, PROMPT, draw[L]), "ties": ties})
                df[f"gap_r{rnd}_d{d}"] = gaps     # raw, per redraw
                for key in extras[0]:
                    df[f"{key}_r{rnd}_d{d}"] = [e[key] for e in extras]
                redraw_gaps.append(gaps)
                redraw_extras.append(extras)
                print(f"  {name} redraw {d}: gap per L = {gaps}  [{oracle.calls} LLM calls, {oracle.defaulted} defaulted to A]")

            mean_gaps = [sum(g[i] for g in redraw_gaps) / N_REDRAWS for i in range(len(Ls))]
            df[f"gap_{rnd}"] = mean_gaps
            df[f"optimal_{rnd}"] = optimum
            df[f"avg_gap_{rnd}"] = [g / total_pairs for g in mean_gaps]
            df[f"ratio_gap_{rnd}"] = 1 + df[f"gap_{rnd}"] / df[f"optimal_{rnd}"]
            extra_keys[name] = list(redraw_extras[0][0])     # diagnostics + ties
            for key in extra_keys[name]:
                df[f"{key}_{rnd}"] = [sum(e[i][key] for e in redraw_extras) / N_REDRAWS
                                      for i in range(len(Ls))]
            print(f"  {name} round {rnd}: mean gap per L = {[round(g, 2) for g in mean_gaps]}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for algo in ALGOS:
        df = dfs[algo_name(algo)]
        for prefix in ["optimal", "ratio_gap", "avg_gap", "gap", *extra_keys[algo_name(algo)]]:
            df[prefix] = run_mean(df, prefix)
        df.to_csv(csv_path(algo, n), index=False)


def plot_size(n: int) -> None:
    """Plots for `n` candidates, from the saved CSVs."""
    dfs = {}
    for algo in ALGOS:
        label = algo_label(algo)
        df = dfs[label] = pd.read_csv(csv_path(algo, n))
        plot_gap(df, algo.upper_bounds(df["optimal"], df["L"], n), label,
                 f"{label} ({n} candidates)", OUT_DIR / f"{algo_name(algo)}_{n}_gap.png")
    plot_compare(dfs, f"Wrapper algorithms compared ({n} candidates)",
                 OUT_DIR / f"compare_{n}.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for n in CANDIDATE_SIZES:
        if "--plot-only" not in sys.argv:
            run_size(n)
        plot_size(n)


if __name__ == "__main__":
    main()
