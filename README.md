# HedgeBench

HedgeBench studies how rebalancing frequency and transaction fees affect the
error of delta hedging a European call. It sells one call at its
Black–Scholes price, then replays a price path while a strategy decides when
to trade the underlying. At expiry the hedge is closed and the payoff is paid.
The cash left over is the **hedging error**: zero for a perfect hedge, negative
for a loss. Interest is zero and volatility is fixed during each replay.

Documentation, including the API reference and a tutorial:
https://akokoha.github.io/hedgebench/

## What is in the package

| Module | Role |
|---|---|
| `hedgebench.models` | Black–Scholes `bs_price` and `bs_delta`; seeded GBM paths with `simulate_gbm` |
| `hedgebench.data` | `load_binance_klines` reads the bundled BTCUSDT 5-minute ZIPs; `estimate_volatility` |
| `hedgebench.strategies` | `no_hedge_target`, `periodic_delta_target` (every *k* steps), `band_delta_target` (when the delta gap exceeds a threshold) |
| `hedgebench.engine` | `run_backtest` replays one path with a one-step execution delay and full cash accounting |
| `hedgebench.metrics` | `hedging_rmse`, `summarize_results`, `plot_comparison` |
| `hedgebench.types` | `HedgingConfig` (strike, sigma, fee rate) and `BacktestResult` |

## Installation

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/). From the
repository root:

```bash
uv sync --locked
```

This installs the package with NumPy, SciPy, pandas, Matplotlib and pytest
(the default `dev` dependency group), so `uv run pytest` works right away.
Add `--group docs` to build the documentation with Sphinx. The BTC data is
included in the repository, so nothing is downloaded at run time.

## Usage

Hedge one simulated seven-day path hourly, with a 5 basis point fee:

```python
from functools import partial

import pandas as pd

from hedgebench.engine import run_backtest
from hedgebench.metrics import summarize_results
from hedgebench.models import simulate_gbm
from hedgebench.strategies import periodic_delta_target
from hedgebench.types import HedgingConfig

# One GBM path on a 5-minute grid over 7 days.
spot = simulate_gbm(
    s0=100, mu=0, sigma=0.6, n_steps=2016,
    dt_years=5 / (365 * 24 * 60), n_paths=1, seed=524,
)[0]
path = pd.DataFrame({
    "timestamp": pd.date_range("2025-01-01", periods=spot.size, freq="5min", tz="UTC"),
    "spot": spot,
})

config = HedgingConfig(strike=100, sigma=0.6, fee_rate=0.0005)
strategy = partial(periodic_delta_target, every=12)  # rebalance every hour
result = run_backtest(path, config, strategy, strategy_name="hourly")
print(summarize_results(result))
```

This prints a hedging error of about -0.27, with fees of 0.19 over 163 trades.
`result.history` has one row per price point, with the position, cash,
equity, trades and fees.

A strategy is any function `f(step, delta, position)` that returns a target
position in [0, 1], or `None` to keep the current position. Bind extra
parameters with `functools.partial`, as above.

## Examples

```bash
uv run python examples/basic_hedging.py
uv run python examples/historical_demo.py
```

- `basic_hedging.py` compares no hedge, hourly delta hedging and a 0.05 band
  on one simulated path.
- `historical_demo.py` estimates volatility from January 2025 BTCUSDT prices
  and replays February.

Both print a summary table and save a comparison figure to `results/`. The
[tutorial](https://akokoha.github.io/hedgebench/tutorial.html) walks through
their output.

## Experiments

```bash
uv run python experiments/run_experiments.py --n-paths 500 --seed 524 --output results
```

This runs three experiments: rebalancing frequency without fees, a grid of fee
rates against periodic and band strategies, and the historical February
replay. It takes about a minute. It writes `config.json`, per-path and summary
tables, and figures. Use `--n-paths 20` for a quick check. The 500-path
reference output is committed in `experiments/reference/`, and the
[experiments page](https://akokoha.github.io/hedgebench/experiments.html)
describes the setup.

## Metrics

- `hedging_rmse(errors)` is `sqrt(mean(errors**2))` over one terminal error per
  path. Do not pass the equity series of a single path.
- `summarize_results(result)` returns `strategy_name`, `initial_premium`,
  `hedging_error`, `total_fees`, `trade_count` and `turnover`. Trade count,
  fees and turnover (`sum(abs(trade_qty) * spot)`) include the final
  liquidation.
- `plot_comparison(results, output_path)` saves equity, position and
  cumulative fee plots for results on the same path.

Money is in quote currency, and positions are in units of the underlying. The
premium comes from the model, so results are model-conditioned hedging errors,
not profits available in an option market.

## Tests and documentation

```bash
uv run pytest
uv sync --locked --group docs
uv run sphinx-build -W -b html docs docs/_build/html
uv run sphinx-build -W -b doctest docs docs/_build/doctest
```

GitHub Actions runs pytest and both examples on every push and pull request
to `main`. It also builds the documentation with warnings as errors and runs
the doctests. Each push to `main` publishes the documentation to GitHub Pages.
The full experiment sweep is not part of CI.

## Local verification

Checked on a fresh clone on 2026-12-04 with Python 3.13:

- `uv sync --locked`, then `uv run pytest`: 258 passed.
- Both examples ran offline. The usage example above printed a hedging error of -0.272.
- `uv sync --locked --group docs`, then the Sphinx HTML build with `-W`: passed with no warnings.
- Sphinx doctest build with `-W`: 45 tests passed.

## Repository layout

```
src/hedgebench/   package source
tests/            pytest suite
examples/         runnable example scripts
experiments/      experiment runner and committed reference results
docs/             Sphinx documentation
data/             bundled BTCUSDT 5-minute data (see data/README.md)
```

## Team

APC 524 final project. Weiran Wang (models and data), Ruirong Feng (replay
engine, examples and tutorial), Lixin Xu (strategies and experiments) and
Chang Xu (packaging, metrics, CI and documentation).
