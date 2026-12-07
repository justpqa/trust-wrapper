# trust-wrapper

Experiments on "wrapper" algorithms that turn noisy pairwise LLM judgments into a consistent ranking.

An LLM judge compares candidates pairwise (each unordered pair asked once, giving a tournament). Wrapper algorithms instead compare candidates against a small set of L auxiliary opponents and rank from those results. The experiments measure how many of the tournament's verdicts each ranking overturns beyond the exact optimum (minimum feedback arc set).

## Algorithms

- `algo_win_count.py` – rank by how many auxiliaries each candidate beats.
- `algo_kwiksort.py` – build a KwikSort tree over the auxiliaries; candidates are ranked by their path down the tree.

## Files

- `common.py` – LLM judge, exact optimum, plotting helper
- `oracle.py` / `judge_oracle.py` – Ollama next-token oracle and judge/tournament wrappers
- `city_pool.txt` – pool of candidate items
- `run_experiments.py` – runs all algorithms on 10 and 20 candidates with L = 2, 4, ..., n-2
- `results/` – output CSVs and plots

## Usage

Requires Python 3, `requests`, `pandas`, `matplotlib`, and a local [Ollama](https://ollama.com) server.

```
python run_experiments.py
```

## License

MIT – see [LICENSE](LICENSE).
