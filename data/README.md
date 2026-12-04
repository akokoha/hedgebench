# Data

Source: Binance Vision
Instrument: BTCUSDT spot
Interval: 5 minutes
Period: January–February 2025
Timezone: UTC

The original ZIP files are stored in raw/.
CSV files have no header. Timestamps are in microseconds since the Unix epoch.
The loader reads each ZIP directly and pairs the kline's open price with
its open time in UTC. It checks that timestamps increase by exactly five
minutes without gaps or duplicates.
Official checksum files are included.
Validation results and download URLs are recorded in verification.json.

January is used for parameter estimation.
February is used for the historical-path demonstration.
These files contain underlying prices, not option quotes.

Dataset terms:
https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md
