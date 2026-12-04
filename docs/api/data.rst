Historical data
===============

The loader reads the headerless CSV directly from a bundled Binance spot ZIP.
It uses the kline open price at the kline open time, interpreting timestamps
as microseconds since the Unix epoch and returning UTC datetimes. It rejects
gaps, duplicates, out-of-order rows and invalid prices rather than filling or
sorting them.

Volatility is estimated from equally spaced log returns using their sample
standard deviation, annualized on a 365-day year. For the historical demo,
estimate volatility on January 2025 and keep it fixed for the February 2025
replay. The series consists of underlying spot prices, not option quotes.

.. automodule:: hedgebench.data
   :members: load_binance_klines, estimate_volatility
