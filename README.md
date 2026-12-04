# HedgeBench

A course project studying how rebalancing frequency and transaction fees affect
option hedging error. We sell one European call and hedge with its underlying,
using zero interest and fixed volatility during each replay.

## Setup and checks

Use Python 3.11 or later. From the repository root:

```bash
uv sync --locked --extra dev --extra docs
uv run pytest
uv run sphinx-build -W -b html docs docs/_build/html
uv run sphinx-build -W -b doctest docs docs/_build/doctest
```

Open `docs/_build/html/index.html` for the API documentation. Dependencies are
recorded in `uv.lock`. Tests and documentation builds do not download market data.

## Metrics

Import functions from `hedgebench.metrics` and shared types from `hedgebench.types`.

- `hedging_rmse(errors)`: `sqrt(mean(errors**2))`, using one terminal error per
  path. Do not use the equity time series from a single path.
- `summarize_results(result)`: returns `strategy_name`, `initial_premium`,
  `hedging_error`, `total_fees`, `trade_count` and `turnover`.
  Fees are summed over history; trade count counts nonzero `trade_qty` rows;
  turnover is `sum(abs(trade_qty) * spot)`. These include final liquidation.
- `plot_comparison(results, output_path)`: saves equity, position and cumulative
  fee plots. Pass results from the same price path. It uses the Agg backend
  so it can run without a display, and closes the figure after saving.

All monetary metrics use quote currency. Hedging error is final cash after
liquidation, fees and option payoff. The initial premium comes from the model,
so results are model-conditioned hedging errors, not observed option-market profits.

## Examples and experiments

All four modules are on `main`: models and data (`hedgebench.models`,
`hedgebench.data`), the replay engine (`hedgebench.engine`), strategies
(`hedgebench.strategies`) and metrics. From the repository root:

```bash
uv run python examples/basic_hedging.py
uv run python examples/historical_demo.py
uv run python experiments/run_experiments.py --n-paths 20 --seed 524 --output results/smoke
uv run python experiments/run_experiments.py --n-paths 500 --seed 524 --output results
```

`basic_hedging.py` replays one simulated seven-day path and needs no data.
`historical_demo.py` estimates volatility from the January [data ZIP](data/README.md)
and replays February. Both print a summary table and save a figure to
`results/`. The tutorial in the documentation walks through their output.
The 500-path reference results are committed in `experiments/reference/`.
Generated results, extracted CSVs, virtual environments and documentation
builds are ignored by Git.

CI has `tests` and `docs` jobs for pushes/PRs to `main` and manual runs. The
tests job runs pytest and both examples. The docs job builds with warnings as
errors and uploads `hedgebench-docs-html`, retained for 30 days. Each push to
`main` also publishes the documentation to GitHub Pages:
https://akokoha.github.io/hedgebench/ Full
experiments are not part of PR CI.

## Local verification

Checked on a fresh clone of `main` on 2026-12-04 with Python 3.13:

- `uv sync --locked --extra dev --extra docs`, then `uv run pytest`: 258 passed.
- Both examples ran offline and printed the output shown in the tutorial.
- Sphinx HTML build with `-W`: passed with no warnings.
- Sphinx doctest build with `-W`: 30 checks passed.
