"""Transparent public-text sentiment proxies; not a measure of all investors."""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except Exception:
    _VADER = None

_POSITIVE = {
    "beat", "growth", "upgrade", "surge", "record", "strong", "profit",
    "bullish", "optimistic", "approval", "launch", "outperform", "buyback",
}
_NEGATIVE = {
    "miss", "decline", "downgrade", "crash", "weak", "loss", "bearish",
    "fear", "lawsuit", "fraud", "default", "warning", "selloff", "cut",
}


def score_headline(text: str) -> float:
    """Return a bounded headline polarity score in [-1, 1]."""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if not clean:
        return 0.0
    if _VADER is not None:
        return float(_VADER.polarity_scores(clean)["compound"])
    words = re.findall(r"[a-z]+", clean.lower())
    if not words:
        return 0.0
    return max(-1.0, min(1.0, (sum(w in _POSITIVE for w in words)
                              - sum(w in _NEGATIVE for w in words)) / max(3, len(words) ** 0.5)))


def analyse_headlines(headlines: Iterable[str]) -> dict:
    """Summarise polarity, disagreement, dispersion and coverage."""
    rows = [str(x).strip() for x in headlines if str(x).strip()]
    scores = [score_headline(x) for x in rows]
    if not scores:
        return {
            "headline_count": 0, "mean_sentiment": 0.0,
            "sentiment_dispersion": 0.0, "disagreement": 0.0,
            "attention_proxy": 0.0, "label": "No headline sample",
        }
    mean = sum(scores) / len(scores)
    variance = sum((x - mean) ** 2 for x in scores) / len(scores)
    positive = sum(x > 0.05 for x in scores)
    negative = sum(x < -0.05 for x in scores)
    directional = positive + negative
    disagreement = min(1.0, 2 * min(positive, negative) / directional) if directional else 0.0
    label = "Positive tone" if mean > 0.12 else "Negative tone" if mean < -0.12 else "Mixed / neutral tone"
    return {
        "headline_count": len(rows),
        "mean_sentiment": round(mean, 4),
        "sentiment_dispersion": round(variance ** 0.5, 4),
        "disagreement": round(disagreement, 4),
        "attention_proxy": round(min(1.0, len(rows) / 20), 4),
        "label": label,
        "scores": scores,
    }
