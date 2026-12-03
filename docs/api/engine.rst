Replay engine
=============

The engine sells one European call at its model price and replays a price
path while a strategy hedges it with the underlying. Money is in quote
currency and positions are in underlying units. The rate is zero, cash earns
no interest and may go negative.

Timing
------

For price points ``0, ..., N``, where ``N`` is expiry:

1. At point 0 the call is sold at its model price, which is the opening cash.
   The position is zero, and the strategy chooses a target for the next point.
2. At each point ``1 <= i < N`` the pending target is executed at the current
   price and the fee is charged. The engine then values the call, computes its
   delta and, if ``i + 1 < N``, asks the strategy for the next target. The
   point before expiry sends no new order.
3. At point ``N`` the remaining hedge is closed, the closing fee is charged and
   the payoff ``max(S_N - K, 0)`` is paid. The final cash is the hedging error.

Every order therefore runs one price step after it is chosen. The strategy
only sees the current step, delta and position, never later prices. The
hedging error is measured against the model premium, not a traded option
price.

Trades and fees
---------------

A trade from ``position`` to ``target`` moves ``dq = target - position``
units, costs ``fee = fee_rate * abs(dq) * spot`` and changes cash by
``-dq * spot - fee``. Hand check with a 1% fee: from cash 10, buying 0.5 at 100
leaves cash -40.5 after a fee of 0.5. Closing at 110 costs a fee of 0.55 and,
with strike 100, a payoff of 10, so final cash is 3.95.

Run the engine tests from the repository root::

   uv run pytest tests/test_engine.py

.. automodule:: hedgebench.engine
   :members: execute_trade, settle_option, run_backtest
