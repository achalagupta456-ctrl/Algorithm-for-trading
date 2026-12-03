"""Leakage-aware baseline market learner and cost-aware research backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score

FEATURES = [
    "ret_1", "ret_5", "ret_10", "vol_10", "vol_20",
    "ema_gap", "rsi_14", "macd_gap", "volume_z", "range_pct",
]


def download_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    data = yf.download(ticker, start=start, end=end, auto_adjust=True,
                       progress=False, threads=False)
    if data.empty:
        raise ValueError("No market data returned. Check ticker, dates, or data availability.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Market data is missing columns: {sorted(missing)}")
    return data[list(required)].sort_index().dropna()


def build_features(prices: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Features at t predict direction of close[t+horizon] vs close[t]."""
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least one session.")
    close, volume = prices["Close"], prices["Volume"]
    out = pd.DataFrame(index=prices.index)
    out["ret_1"] = close.pct_change()
    out["ret_5"] = close.pct_change(5)
    out["ret_10"] = close.pct_change(10)
    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["vol_20"] = out["ret_1"].rolling(20).std()
    ema_12, ema_26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    out["ema_gap"] = ema_12 / ema_26 - 1
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))
    macd = ema_12 - ema_26
    out["macd_gap"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    vol_mean, vol_std = volume.rolling(20).mean(), volume.rolling(20).std()
    out["volume_z"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    out["range_pct"] = (prices["High"] - prices["Low"]) / close
    future_return = close.shift(-horizon) / close - 1
    out["forward_return"] = future_return
    out["target"] = (future_return > 0).astype(float)
    return out.replace([np.inf, -np.inf], np.nan).dropna()


def train_and_evaluate(prices: pd.DataFrame, horizon: int = 1,
                       test_fraction: float = 0.2, threshold: float = 0.55,
                       cost_bps: float = 10.0) -> dict:
    """Train on the past, evaluate on the later holdout; never shuffle."""
    frame = build_features(prices, horizon)
    if len(frame) < 160:
        raise ValueError(f"Only {len(frame)} usable rows. Use a longer date range (ideally 3+ years).")
    split = int(len(frame) * (1 - test_fraction))
    train, test = frame.iloc[:split], frame.iloc[split:]
    if train["target"].nunique() < 2 or test["target"].nunique() < 2:
        raise ValueError("The chronological split contains only one target class. Try a different range.")
    model = HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.06, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=42,
    )
    model.fit(train[FEATURES], train["target"].astype(int))
    probability = model.predict_proba(test[FEATURES])[:, 1]
    prediction = (probability >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(test["target"], prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(test["target"], prediction)),
        "brier_score": float(brier_score_loss(test["target"], probability)),
        "roc_auc": float(roc_auc_score(test["target"], probability)),
    }
    # Signals formed at close t are applied to the following bar.
    position = (probability >= threshold).astype(float)
    position = pd.Series(position, index=test.index).shift(1).fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    cost = cost_bps / 10000.0
    net_returns = position * test["forward_return"] - turnover * cost
    benchmark = test["forward_return"]
    equity = (1 + net_returns).cumprod()
    benchmark_equity = (1 + benchmark).cumprod()
    drawdown = equity / equity.cummax() - 1
    annual_factor = 252 / max(1, horizon)
    ann_return = float(equity.iloc[-1] ** (annual_factor / len(equity)) - 1) if len(equity) else 0.0
    ann_vol = float(net_returns.std(ddof=1) * np.sqrt(annual_factor)) if len(net_returns) > 1 else 0.0
    results = pd.DataFrame({
        "strategy": equity, "benchmark": benchmark_equity,
        "probability_up": probability, "position": position,
        "strategy_return": net_returns, "benchmark_return": benchmark,
    }, index=test.index)
    latest = build_features(prices, horizon=1)
    latest_model = model
    # Refit on all labelled observations for the latest estimate, excluding the unlabelled tail.
    latest_model.fit(frame[FEATURES], frame["target"].astype(int))
    current = latest.iloc[-1][FEATURES].to_frame().T
    latest_probability = float(latest_model.predict_proba(current[FEATURES])[:, 1][0])
    return {
        "metrics": metrics,
        "backtest": {
            "annualised_return": ann_return,
            "annualised_volatility": ann_vol,
            "max_drawdown": float(drawdown.min()),
            "exposure": float(position.mean()),
            "total_return": float(equity.iloc[-1] - 1),
            "benchmark_return": float(benchmark_equity.iloc[-1] - 1),
            "cost_bps": float(cost_bps),
        },
        "latest_probability_up": latest_probability,
        "latest_signal": "RESEARCH LONG" if latest_probability >= threshold else "NO LONG SIGNAL",
        "results": results,
        "model": latest_model,
        "feature_importance_note": "HistGradientBoosting does not expose native feature_importances_; use permutation importance on a held-out set for interpretation.",
        "rows": len(frame),
        "split_date": str(test.index[0].date()),
    }
