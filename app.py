from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantmind.behavior import analyse_headlines
from quantmind.engine import download_prices, train_and_evaluate

st.set_page_config(page_title="QuantMind | Behavioural Quant Lab", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1400px}
.hero {padding: 1.4rem 1.6rem; border: 1px solid rgba(128,128,128,.25); border-radius: 18px;
background: linear-gradient(115deg, rgba(41,98,255,.13), rgba(0,180,160,.08));}
.muted {opacity:.72}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>QUANTMIND</h1><h3>Behavioural Quant Research Platform</h3><p class="muted">Market learning · crowd-sentiment proxies · walk-forward evaluation · risk-aware research</p></div>', unsafe_allow_html=True)
st.warning("Research only. No live orders, no guaranteed returns, and no personalized investment recommendations. Begin with paper trading.")
with st.sidebar:
    st.header("Research configuration")
    ticker = st.text_input("Ticker", "^NSEI", help="Examples: ^NSEI, RELIANCE.NS, TCS.NS, AAPL")
    start = st.date_input("History start", date.today() - timedelta(days=365 * 5))
    end = st.date_input("History end (exclusive)", date.today())
    horizon = st.selectbox("Forecast horizon", [1, 2, 3, 5], index=0)
    threshold = st.slider("Research signal threshold", 0.50, 0.75, 0.55, 0.01)
    cost_bps = st.slider("Estimated transaction cost (basis points)", 0, 50, 10)
    run = st.button("Train & evaluate", type="primary", use_container_width=True)

left, right = st.columns([1.25, 1])
with left:
    st.subheader("01 / Market learning")
    st.write("A compact gradient-boosting model learns from lagged price, volatility, momentum, and volume features. Evaluation uses a later chronological holdout, not a random split.")
with right:
    st.subheader("02 / Behavioural lens")
    st.write("Headline polarity, disagreement, dispersion, and sample size act as context indicators. They are not a representative survey of investors.")

if run:
    if start >= end:
        st.error("The start date must be earlier than the end date.")
    else:
        try:
            with st.spinner("Downloading data, engineering features, and evaluating the model…"):
                prices = download_prices(ticker.strip(), start.isoformat(), end.isoformat())
                output = train_and_evaluate(prices, horizon=horizon, threshold=threshold, cost_bps=cost_bps)
            st.session_state["output"] = output
            st.session_state["ticker"] = ticker.upper().strip()
        except Exception as exc:
            st.error(f"Could not complete the run: {exc}")

if "output" in st.session_state:
    out = st.session_state["output"]
    m, b = out["metrics"], out["backtest"]
    st.divider()
    st.subheader(f"Research results · {st.session_state['ticker']}")
    st.caption(f"{out['rows']:,} usable observations · holdout begins {out['split_date']} · forecast horizon {horizon} session(s)")
    cols = st.columns(5)
    cols[0].metric("Probability of up move", f"{out['latest_probability_up']:.1%}")
    cols[1].metric("Holdout accuracy", f"{m['accuracy']:.1%}")
    cols[2].metric("Balanced accuracy", f"{m['balanced_accuracy']:.1%}")
    cols[3].metric("Strategy total return", f"{b['total_return']:.1%}")
    cols[4].metric("Maximum drawdown", f"{b['max_drawdown']:.1%}")
    st.info(f"Latest model output: **{out['latest_signal']}**. This is a model classification, not a buy/sell instruction.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=out["results"].index, y=out["results"]["strategy"], name="Strategy equity"))
    fig.add_trace(go.Scatter(x=out["results"].index, y=out["results"]["benchmark"], name="Buy-and-hold benchmark"))
    fig.update_layout(title="Chronological holdout: growth of ₹1 (before taxes; configured costs included)", yaxis_title="Equity multiple", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Brier score", f"{m['brier_score']:.3f}", help="Lower is better for probability calibration.")
    c2.metric("ROC AUC", f"{m['roc_auc']:.3f}")
    c3.metric("Annualised volatility", f"{b['annualised_volatility']:.1%}")
    c4.metric("Market exposure", f"{b['exposure']:.1%}")
    st.caption(out["feature_importance_note"])
    st.download_button("Download holdout results (CSV)", out["results"].to_csv().encode("utf-8"), file_name="quantmind_holdout.csv", mime="text/csv")

st.divider()
st.subheader("03 / Public narrative pulse")
st.write("Paste public headlines, one per line. The app scores only the text supplied; it does not scrape private conversations or claim to infer the thoughts of an entire population.")
headline_text = st.text_area("Headline sample", placeholder="Company reports stronger-than-expected quarterly growth\nAnalysts cut outlook amid rising costs\nInvestors await central bank decision", height=130)
if st.button("Analyse headline sample"):
    pulse = analyse_headlines(headline_text.splitlines())
    a, b, c, d = st.columns(4)
    a.metric("Tone", pulse["label"])
    b.metric("Mean polarity", f"{pulse['mean_sentiment']:+.2f}")
    c.metric("Disagreement", f"{pulse['disagreement']:.0%}")
    d.metric("Sample size", pulse["headline_count"])
    st.caption(f"Text dispersion: {pulse['sentiment_dispersion']:.2f} · Attention proxy: {pulse['attention_proxy']:.0%}")
    st.progress((pulse["mean_sentiment"] + 1) / 2)
    st.caption("Small, selected headline samples can be biased, duplicated, sarcastic, or unrepresentative. Treat these values as exploratory context only.")

with st.expander("How to interpret the system"):
    st.markdown("""
    - **Probability** is a model estimate conditional on historical features, not a certainty.
    - **Accuracy** alone does not establish profitability. Inspect calibration, drawdown, turnover, and performance across different regimes.
    - **Backtest** is a simplified long/cash simulation. It omits taxes, market impact, shorting, order-book depth, and execution delays.
    - **Behavioural metrics** describe the submitted headline sample, not the population as a whole.
    - **Model drift** is expected. Re-evaluate out of sample and paper trade before considering any real capital.
    """)
st.caption("QuantMind · Open research prototype · No broker connection or automatic execution.")
