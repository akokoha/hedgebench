:orphan:

Experiments
===========

Three fixed experiments compare hedging strategies for one short European
call. Results are terminal hedging errors under the Black–Scholes model,
or a hedging simulation on a historical price path. They are not market
arbitrage profits.

Reproduce all results from the repository root::

   uv run python experiments/run_experiments.py --n-paths 500 --seed 524 --output results

Run a quick smoke test with ``--n-paths 20``, and a single experiment with
``--experiments frequency``. The script writes ``config.json`` with every
parameter, the seed and the number of paths, and one folder per experiment.
Generated output stays in ``results/``, which is not committed.

A small reference copy of the 500-path run is committed in
``experiments/reference/``: ``config.json``, the three ``summary.csv`` tables
and the main figures. Per-path tables and showcase histories are not
committed; rerun the command above to rebuild them.

Setup
-----

Simulated paths are GBM with ``s0 = 100``, ``mu = 0`` and ``sigma = 0.6``, on a
5-minute grid over 7 days (``n_steps = 2016``, ``dt_years = 5 / (365 * 24 * 60)``).
The option is a short call with ``strike = 100``. The frequency and cost
experiments use the same batch of paths, and every strategy sees the same
paths and option parameters. Strategies differ only in when they decide.
The price grid is never thinned, so every strategy keeps the same one-step
execution delay.

Metrics
-------

The hedging error of one path is the final cash after liquidating the hedge,
paying all fees and paying the call payoff. It is in quote currency. Across
paths, the main error metric is the RMSE of terminal errors. The summary also
reports the mean and standard deviation of the error. Cost metrics are mean
total fees, mean trade count and mean turnover, ``sum(abs(trade_qty) * spot)``.
Fees, trades and turnover include the final liquidation.

Frequency experiment
--------------------

Zero fees. The periodic strategy rebalances every 1, 6, 12 or 48 steps
(5 minutes, 30 minutes, 1 hour, 4 hours). Output: ``frequency/summary.csv``,
per-path rows in ``frequency/per_path.csv`` and ``frequency/rmse_vs_interval.png``.

Cost experiment
---------------

Fee rates of 0, 1, 5 and 10 bps. These are experiment parameters, not the fees
of any real exchange. At each fee rate the script compares periodic
rebalancing every 1, 12 or 48 steps with band rebalancing at thresholds 0,
0.05 and 0.10, in underlying units. A zero band trades whenever delta moves,
so it matches rebalancing every step, and the two lines overlap in the plot.
Output: ``cost/summary.csv``,
``cost/per_path.csv`` and ``cost/rmse_and_fees_vs_fee_rate.png``.

Historical demo
---------------

Sigma is estimated from the January 2025 BTCUSDT 5-minute opens and held
fixed over February. The strike is the first February open, and expiry is the
last available February open, not the price after the month ends. No
missing end point is filled in. The demo compares no hedge, periodic hourly
rebalancing and a 0.05 band at a 5 bps fee rate. Output:
``historical/summary.csv``, one history file per strategy,
``historical/comparison.png`` and ``historical/price.png``.

Interpretation limits
---------------------

Results come from a finite number of paths, so small differences between
strategies may be sampling noise. Without fees, error should shrink on
average as rebalancing gets more frequent, but not on every path. The
historical demo is a single path and supports no statistical conclusion.
All numbers reported elsewhere come from the script's output.
