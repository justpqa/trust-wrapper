# TrustWrapper

Experiments on "wrapper" algorithms that turn noisy pairwise LLM judgments into a consistent ranking.

An LLM judge compares candidates pairwise (each unordered pair asked once, giving a tournament). Wrapper algorithms instead compare candidates against a small set of L auxiliary opponents and rank from those results. The experiments measure how many of the tournament's verdicts each ranking overturns beyond the exact optimum (minimum feedback arc set).

## Layout

```
trust_wrapper/                  the library: task- and model-independent
  algorithms/
    bordawrapper.py             Borda wrapper: the candidate that beats more auxiliaries wins
    kwiksortwrapper.py          KwikSort wrapper: the candidate further left down a KwikSort tree over the auxiliaries wins
    verdict.py                  Verdict (what every compare returns)
  oracles/
    base.py                     Oracle interface: p_first(prompt, first, second)
    llm.py                      LLMOracle: reads P(A) / P(B) from a model's next token, one call per pair
    ollama.py                   OllamaOracle: LLMOracle backed by a local Ollama server
  evaluation.py                 tournament of verdicts, back arcs, exact optimum (min feedback arc set)
experiments/
  common.py                     ranking from compare, tie counts, diagnostics, averaging, plotting
  city/                         one folder per experiment: script, its data, its results
    run.py
    city_pool.txt
    results/
```

## Using an algorithm

Every algorithm has one entry point, `compare`. It takes an oracle, two candidates, a ranking prompt (a template with `{first}` and `{second}` placeholders, shown to the model as options A and B) and the auxiliary candidates:

```python
from trust_wrapper.algorithms import kwiksortwrapper as algo
from trust_wrapper.oracles.ollama import OllamaOracle

oracle = OllamaOracle("gemma3:4b")
v = algo.compare(oracle, candidate1, candidate2, prompt, aux)
bool(v)       # True if candidate1 ranks above candidate2
v.tiebreak    # True if the auxiliaries couldn't separate them and the alphabetical tie-break decided
```

A verdict depends only on the two candidates and the auxiliaries, so with a fixed `aux` the verdicts over a whole candidate set are consistent and sorting by them gives a ranking (`experiments.common.rank_by_compare` does this and counts tie-breaks).

## Swapping the oracle

- Another LLM backend (OpenAI, vLLM, ...): subclass `LLMOracle` and implement `next_token_distribution(text)`. Caching, the alphabetical presentation order and the A/B readout come with it.
- Anything else (human labels, a ground-truth table, a synthetic noisy oracle): subclass `Oracle` and implement `p_first(prompt, first, second)`.

## Adding an experiment

Make `experiments/<name>/` with an empty `__init__.py`, a `run.py`, any data it needs, and write outputs to `experiments/<name>/results/`. The experiment owns the ranking prompt, the candidate pool and the choice of oracle.

## Install

Python 3.9+. The package installed is the library, `trust_wrapper`; the experiments stay in the repo.

Use it in another project, straight from GitHub:

```
pip install "trust-wrapper[ollama] @ git+https://github.com/justpqa/trust-wrapper.git"
```

Or clone it to work on it, or to run the experiments (editable install, so your changes take effect without reinstalling):

```
git clone https://github.com/justpqa/trust-wrapper.git
cd trust-wrapper
pip install -e ".[experiments]"
```

Extras: `ollama` adds `requests` for `OllamaOracle`; `experiments` adds that plus `pandas` and `matplotlib`. The core needs only `numpy` and `scipy`. An editable install needs a recent pip (`pip install -U pip`).

## Running the experiments

Needs a local [Ollama](https://ollama.com) server with the model pulled (`ollama pull gemma3:4b`). From the repo root:

```
python -m experiments.city.run
python -m experiments.city.run --plot-only   # replot from saved CSVs
```

Each experiment writes one CSV per algorithm and candidate-set size to `experiments/<name>/results/`. Its columns, for every L, are `gap` (verdicts overturned beyond the optimum), `optimal`, `avg_gap`, `ratio_gap`, `ties` (candidate pairs decided by the alphabetical tie-break) and any per-algorithm diagnostics (e.g. KwikSort's `depth`). Each comes as a mean over rounds, per round (`_<round>`), and, for `gap`, `ties` and the diagnostics, per redraw (`_r<round>_d<redraw>`).

## License

MIT – see [LICENSE](LICENSE).
