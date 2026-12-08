"""Non-neural and domain baselines: VADER (Hutto & Gilbert, 2014) and FinBERT (Araci, 2019)."""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from ..config import FINANCE_MODEL
from .runtime import cached_predict, load, run_logits


@lru_cache(maxsize=1)
def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


def vader_scores(texts: Sequence[str]) -> np.ndarray:
    """VADER compound score in [-1, 1] for each text."""
    analyzer = _vader()
    return np.array([analyzer.polarity_scores(t)["compound"] for t in texts], dtype=np.float32)


def polarity_label(score: float, threshold: float = 0.05) -> str:
    """VADER's conventional cut-offs."""
    if score >= threshold:
        return "positive"
    if score <= -threshold:
        return "negative"
    return "neutral"


def finbert_scores(texts: Sequence[str], progress=None) -> np.ndarray:
    """FinBERT P(positive) - P(negative) in [-1, 1] for each text."""
    _, model = load(FINANCE_MODEL)
    id2label = {i: l.lower() for i, l in model.config.id2label.items()}
    pos = next(i for i, l in id2label.items() if l == "positive")
    neg = next(i for i, l in id2label.items() if l == "negative")

    def compute(batch: list[str]) -> np.ndarray:
        logits = run_logits(FINANCE_MODEL, batch, max_length=96, progress=progress)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    probs = cached_predict(f"finbert:{FINANCE_MODEL}", list(texts), compute, model.config.num_labels)
    return probs[:, pos] - probs[:, neg]
