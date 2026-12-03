Strategies
==========

A strategy decides, at each price step, whether to send a new hedge order.
It receives the step index, the model delta and the position held after
execution, and returns a target position in underlying units or ``None`` for
no new order. The engine executes that target one price step later.
Strategies never handle cash or fees and never see future prices.

Three strategies are provided:

- ``no_hedge_target`` always targets zero, so the short call stays unhedged.
- ``periodic_delta_target`` targets delta whenever ``step % every == 0``,
  including step 0. On a 5-minute grid, ``every`` values of 1, 6, 12 and 48
  mean 5 minutes, 30 minutes, 1 hour and 4 hours.
- ``band_delta_target`` targets delta only when ``abs(delta - position)``
  is strictly greater than ``threshold``. A gap equal to the threshold
  does not trade.

``step`` must be a nonnegative integer, and ``delta`` and ``position`` must be
finite and in [0, 1]. ``every`` must be a positive integer and ``threshold``
finite and nonnegative. Invalid values raise ``ValueError`` when the strategy
is called, including values bound earlier with ``functools.partial``::

   from functools import partial
   from hedgebench.strategies import band_delta_target, periodic_delta_target

   hourly = partial(periodic_delta_target, every=12)
   band = partial(band_delta_target, threshold=0.05)

Run the checks from the repository root::

   uv run pytest tests/test_strategies.py

.. automodule:: hedgebench.strategies
   :members: no_hedge_target, periodic_delta_target, band_delta_target
