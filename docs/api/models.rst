Models
======

The scalar Black–Scholes functions price European calls and puts and calculate
their spot deltas. Time to maturity is expressed in 365-day years and
volatility and the continuously compounded rate are annual decimals. The
default rate is zero, matching the hedge replay. At expiry, the price equals
the payoff; with zero volatility, it equals the discounted deterministic
payoff. At the kink in either case, the call delta is 0.5 and the put delta is
-0.5.

The geometric Brownian motion simulator returns one row per path and includes
the initial spot in column zero. Set a seed for reproducible paths, and use a
timestamp step consistent with `dt_years` when passing a simulated path to
the replay engine.

.. automodule:: hedgebench.models
   :members: bs_price, bs_delta, simulate_gbm
