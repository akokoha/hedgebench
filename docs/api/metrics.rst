Metrics and shared types
========================

Metrics
-------

RMSE uses terminal hedging errors from multiple paths, not equity observations
along a single path. Error, premium, fees and turnover are in quote currency;
position is in underlying units. Fees, trade count and turnover include the
final liquidation trade. The plotting function expects results on the same path.

The tests use a hand-written ledger: initial cash 10, buy 0.5 at 100, then
liquidate at 110 and pay a call payoff of 10. At a 1% fee rate, final cash is
3.95, fees are 1.05, turnover is 105 and trade count is 2.

Run the checks from the repository root::

   uv run pytest tests/test_types.py tests/test_metrics.py
   uv run sphinx-build -W -b html docs docs/_build/html

The README lists experiment commands; these need A/B/C's modules first.

.. automodule:: hedgebench.metrics
   :members: hedging_rmse, summarize_results, plot_comparison

Shared types
------------

.. autoclass:: hedgebench.types.HedgingConfig

.. autoclass:: hedgebench.types.BacktestResult

``Strategy`` is ``Callable[[int, float, float], float | None]``: it receives
step, delta and current position, and returns a target or ``None`` for no new
order. Use ``functools.partial`` to bind a strategy's additional parameters.
