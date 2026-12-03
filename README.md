# QuantMind — Behavioural Quant Research Platform

QuantMind is an educational quantitative-research platform combining an efficient market-learning pipeline, behavioural/sentiment indicators, walk-forward evaluation, and a browser dashboard.

> **Research software, not a profit machine.** It does not guarantee returns, provide personalized investment advice, or place live orders. Predictions are uncertain. Use paper trading first.

## What is included
- **Market learner:** compact feature engineering and a HistGradientBoosting classifier, with chronological holdout evaluation.
- **Behavioural lens:** headline sentiment, disagreement, dispersion, and attention proxies. These are noisy public-text indicators, not a literal measurement of the population's mind.
- **Risk-aware backtest:** next-period signals, turnover-based transaction costs, drawdown, and benchmark comparison.
- **Interactive dashboard:** GitHub Pages demo UI plus a Streamlit research app.
- **No broker keys required:** no live execution or custody of funds.

## Quick start (local)
Requires Python 3.10+.

\`\`\`bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
\`\`\`

Choose a liquid ticker (for example, \`RELIANCE.NS\`, \`^NSEI\`, or \`AAPL\`), set a date range and forecast horizon, then run the research pipeline. Market data is retrieved using yfinance; availability and licensing can change.

## GitHub Pages demo
The static dashboard is a **front-end demonstration** with illustrative data. It is not connected to a live exchange feed and its demo chart is not a trading signal. GitHub Actions publishes it from \`docs/\` when Pages is enabled for the repository (Settings → Pages → Build and deployment → GitHub Actions).

## Streamlit deployment
For a live Python-backed app, deploy this repository on Streamlit Community Cloud:
1. Sign in to Streamlit Community Cloud with GitHub.
2. Select this repository and branch \`main\`.
3. Set the app entry point to \`app.py\`.
4. Deploy. The first build installs \`requirements.txt\`.

## Model design
1. Download adjusted daily OHLCV data.
2. Build lagged returns, moving-average gaps, volatility, RSI, MACD, and volume surprise.
3. Train on earlier observations and evaluate on a later chronological holdout. No random shuffling.
4. Estimate the probability that the forward return is positive.
5. Convert probabilities into a simple long/cash research signal; charge configurable costs on position changes.
6. Report accuracy, balanced accuracy, Brier score, cumulative return, maximum drawdown, and exposure.

The model is deliberately modest and reproducible. A more complex neural network is not automatically better: market data is noisy, non-stationary, and vulnerable to regime shifts. Model selection should be based on out-of-sample performance after costs, not training accuracy.

## Behavioural signal
Paste a small batch of public headlines into the app. QuantMind computes a transparent sentiment proxy and disagreement/dispersion statistics. Headlines are not a representative sample of investors; sentiment is shown as context and is not silently treated as ground truth.

## Responsible use checklist
- Start with paper trading; never connect a broker until independent validation is complete.
- Test multiple market regimes and instruments.
- Include brokerage, taxes, spread, slippage, liquidity, and market impact.
- Avoid look-ahead bias and survivorship bias.
- Monitor calibration and drift; retrain only on a pre-defined schedule.
- Never risk money you cannot afford to lose.

## Project structure
- \`app.py\` — Streamlit research platform
- \`quantmind/engine.py\` — data, features, model, and backtest
- \`quantmind/behavior.py\` — interpretable public-text sentiment metrics
- \`docs/index.html\` — interactive static showcase
- \`tests/\` — basic tests

## Disclaimer
For education and research only. Not financial advice. No return or accuracy level is promised. Verify data rights and applicable regulations before any real-world use.
