# PulseNSE — NIFTY 500 Intraday Intelligence

> **[Open the live PulseNSE website](https://achalagupta456-ctrl.github.io/Algorithm-for-trading/)**

A browser-based research terminal for intraday scalping signals. It is independent of any personal brokerage account and does not place orders.

## Current capabilities
- Multi-symbol CSV import (up to 500 symbols) using timestamp, symbol, open, high, low, close, volume.
- Synthetic demo tape, explicitly labelled as synthetic.
- Rule-based scanner: EMA 9/21 alignment, session VWAP, relative volume, RSI momentum zone and 8-bar breakout/breakdown.
- Transparent signal explanations, indicative ATR-based stop/target levels.
- Historical paper backtest with next-bar entry, stop-first intrabar handling, time exits, position sizing, configurable round-trip costs and equity/drawdown metrics.
- No broker credentials, personal account, live execution or fabricated live prices.

## Run
Open `index.html` in a browser or publish the repository using GitHub Pages.

## CSV schema
`timestamp,symbol,open,high,low,close,volume`

One file may contain multiple symbols. Use completed 1-minute or 5-minute candles. Timestamps should include timezone information where possible. The scanner sorts by timestamp and uses up to 500 symbols.

## Strategy outline
Each completed candle receives up to five confluence points:
1. EMA 9 above/below EMA 21.
2. Close above/below session VWAP.
3. Relative volume above the configured threshold.
4. RSI 14 in a directional momentum band (long 51–72; short 28–49).
5. Close outside the previous eight-bar high/low.

A signal is evaluated at candle close; the backtest enters at the next candle open. Initial stop distance is 1.2 × ATR(14), target is 1.8 × ATR(14), and time exit is configurable. If stop and target are both touched in the same candle, the simulator assumes the stop was hit first. This is conservative but cannot model queue position, spread, latency, partial fills or market impact.

## Data and licensing
The app does not scrape NSE. Real-time scalping needs a compliant, sufficiently low-latency data feed and the appropriate rights for automated/non-display use. NSE publishes its [data sharing and usage policy](https://www.nseindia.in/static/market-data/nse-data-policy) and [real-time data products](https://www.nse.in/static/market-data/real-time-data-subscription). A delayed/public quote should not be treated as an executable scalping feed. Confirm provider terms before automated use or redistribution.

## Important limitations
This is a research prototype, not a validated profitable strategy. Demo data is synthetic and must never be used to infer expected returns. Backtest results are sensitive to the uploaded data, costs, survivorship bias, market regime and execution assumptions. Do not use for live orders without independent validation and appropriate compliance review.
