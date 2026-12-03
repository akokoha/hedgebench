:orphan:

Tutorial
========

This tutorial walks through one replay: what goes in, how cash moves, when
orders execute and how the hedging error is defined. Every number below can
be reproduced from the repository root after ``uv sync --extra dev``.

The setup
---------

We sell one European call with contract multiplier 1 and hedge it with the
underlying. Money is in quote currency (USDT for the BTC data) and positions
are in underlying units. The interest rate is zero, volatility is fixed for
the whole replay, and cash may go negative without financing costs.

A price path is a :class:`pandas.DataFrame` with a UTC ``timestamp`` column
and a ``spot`` column. Timestamps must be strictly increasing, there must be
at least three rows, and every price must be finite and positive. Bad input
raises :class:`ValueError`; the engine never sorts or fills data. The last row
is expiry, and time to expiry at each row is the gap to the last timestamp in
years of ``365 * 24 * 3600`` seconds.

A strategy is any callable ``strategy(step, delta, position)`` that returns a
target position in [0, 1], or ``None`` to leave the position unchanged. Bind
extra parameters with :func:`functools.partial`, for example
``partial(periodic_delta_target, every=12)``.

Cash flows
----------

A trade from ``position`` to ``target`` moves ``dq = target - position`` units.
It costs ``fee = fee_rate * abs(dq) * spot`` and changes cash by
``-dq * spot - fee``. Buying lowers cash, selling raises it, and the fee is
always paid.

Start with 10 in cash and buy 0.5 units at 100 with a 1% fee:

>>> from hedgebench.engine import execute_trade, settle_option
>>> execute_trade(10.0, 0.0, 0.5, 100.0, 0.01)
(-40.5, 0.5, 0.5)

The purchase costs 50 and the fee is 0.5, leaving -40.5. At expiry the price
is 110 and the strike is 100. Settlement first sells the 0.5 units, paying a
fee of 0.55, then pays the call holder ``max(110 - 100, 0) = 10``:

>>> final_cash, fee = settle_option(-40.5, 0.5, 110.0, 100.0, 0.01)
>>> round(final_cash, 2), round(fee, 2)
(3.95, 0.55)

So the account ends with ``-40.5 + 55 - 0.55 - 10 = 3.95``. The engine tests
check exactly this ledger.

Execution rules
---------------

:func:`hedgebench.engine.run_backtest` steps through price points
``0, ..., N``:

1. At point 0 the call is sold at its Black–Scholes price. That premium is the
   opening cash and the position is zero, so equity starts at zero.
2. At each point the strategy sees the current step, the model delta and the
   position, and returns a target. The order fills at the **next** price, so
   every strategy has the same one-step execution delay and never trades on a
   price it has not yet seen.
3. The point just before expiry sends no new order, because it could only
   fill at expiry.
4. At expiry the remaining hedge is closed, the closing fee is charged and the
   call payoff is paid.

The strategy never receives later prices, and the engine does not modify the
input frame. A test changes every price after a chosen point and checks that
all earlier decisions and trades stay the same.

Reading the result
------------------

``run_backtest`` returns a :class:`hedgebench.types.BacktestResult`. Its
``history`` has one row per price point:

- ``delta`` and ``option_value`` are the model delta and price before expiry.
  On the expiry row delta is NaN and the option value is 0, since the payoff
  has been paid.
- ``target_position`` is the order sent at that row, or NaN if none was sent.
- ``position`` and ``cash`` are the state after any execution at that row.
- ``trade_qty``, ``fee`` and ``cumulative_fees`` include the final closing
  trade.
- ``equity`` is ``cash + position * spot - option_value`` before expiry and
  the final cash at expiry.

The **hedging error** is the final cash: premium received, minus the net cost
of all trades and fees, minus the payoff. Zero means the hedge exactly paid
for the option. Because the premium comes from the model rather than a traded
option price, it is a model-conditioned hedging error, not a tradable profit.
:func:`hedgebench.metrics.summarize_results` reduces a result to the error,
total fees, trade count and turnover.

Running the examples
--------------------

Two scripts in ``examples/`` run three strategies (no hedge, an hourly delta
hedge and a 0.05 band hedge) with a 5 bps fee and print one summary row per
strategy.

``basic_hedging.py`` simulates one seven-day GBM path on a five-minute grid
(``s0 = 100``, ``K = 100``, ``sigma = 0.6``, seed 524) and needs no data::

   uv run python examples/basic_hedging.py

``historical_demo.py`` estimates volatility from the January 2025 BTCUSDT
opens in ``data/raw``, then replays February with the strike set to the first
February open. Expiry is the last February open in the file::

   uv run python examples/historical_demo.py

Both scripts save a figure of equity, position and cumulative fees to
``results/``, which is not committed.
