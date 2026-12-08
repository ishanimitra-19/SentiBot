"""Summary statistics for a set of emotion-labelled posts.

Emotions are categories, so "average" needs care:

* MODE    - the emotion expressed by the most posts (and the most common valence
            band). A post "expresses" every emotion the model scores at or above
            EXPRESS_THRESHOLD, so one post can count toward two emotions;
* MEDIAN  - the median valence score, and the "median post": the post sitting at
            the middle of the valence ordering, with the emotion it expresses;
* MEAN    - the mean valence score (with a bootstrap 95% interval) and the mean
            emotion profile, i.e. the average share of each emotion per post;
* OUTLIERS - posts outside Tukey's fences on valence: the inner fences (1.5 x IQR,
            "mild" outliers) and the outer fences (3 x IQR, "extreme" outliers);
            posts with a modified z-score above 3.5 (median/MAD based); and
            confident posts whose dominant emotion is rare in this sample.
            Public opinion is usually peaked at neutral with two opinionated
            tails, so many posts clear the inner fences; the outer fences pick
            out the ones that are unusual even for the tails.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from .models import emotions as E


# A post expresses an emotion when its probability reaches this value. 0.25 gave a
# higher macro-F1 than the default 0.5 on the GoEmotions test split (see
# results/goemotions_eval.json).
EXPRESS_THRESHOLD = 0.25


def expressed_emotions(probs: np.ndarray, labels: Sequence[str],
                       threshold: float = EXPRESS_THRESHOLD) -> list[list[str]]:
    """Non-neutral emotions each post expresses, strongest first."""
    labels = list(labels)
    out = []
    for row in probs:
        hits = [(p, l) for p, l in zip(row, labels) if l != E.NEUTRAL and p >= threshold]
        out.append([l for _, l in sorted(hits, reverse=True)])
    return out


def _round(x, nd: int = 4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(values) < 2:
        v = float(values[0]) if len(values) else float("nan")
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def engagement_weights(scores: Sequence[int | float | None]) -> np.ndarray:
    """log(1 + upvotes) + 1, so popular posts count more without swamping the rest."""
    s = np.array([0 if v is None or (isinstance(v, float) and np.isnan(v)) else max(float(v), 0)
                  for v in scores], dtype=float)
    return np.log1p(s) + 1.0


def tukey_fences(values: np.ndarray, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def modified_z(values: np.ndarray) -> np.ndarray:
    """Iglewicz-Hoaglin modified z-score; robust to the outliers it is looking for."""
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    if mad == 0:
        return np.zeros_like(values)
    return 0.6745 * (values - med) / mad


def verdict(pos: float, neg: float, neu: float) -> str:
    if pos + neg < 0.25:
        lean = "negative" if neg > pos * 1.25 else "positive" if pos > neg * 1.25 else None
        return "mostly neutral" + (f", leaning {lean} among posts that take a side" if lean else "")
    if neg >= 1.5 * pos:
        return "mostly negative"
    if pos >= 1.5 * neg:
        return "mostly positive"
    if neg > 1.15 * pos:
        return "mixed, leaning negative"
    if pos > 1.15 * neg:
        return "mixed, leaning positive"
    return "evenly split"


def summarize(
    valence: np.ndarray,
    dominant: Sequence[str],
    top_emotion: Sequence[str],
    intensity: np.ndarray,
    probs: np.ndarray,
    labels: Sequence[str],
    scores: Sequence[int | float | None] | None = None,
    *,
    rare_share: float = 0.03,
    rare_confidence: float = 0.5,
    n_extremes: int = 5,
) -> dict:
    """All headline numbers for one query. Indices refer to rows of the input arrays."""
    n = int(len(valence))
    if n == 0:
        return {"n": 0}
    valence = np.asarray(valence, dtype=float)
    labels = list(labels)

    # ---- valence: mean / median / mode -------------------------------------
    q1, med, q3 = np.percentile(valence, [25, 50, 75])
    lo_ci, hi_ci = bootstrap_ci(valence)
    bands = [E.band(v) for v in valence]
    band_counts = Counter(bands)
    band_shares = {b: band_counts.get(b, 0) / n for b in E.BANDS}
    weights = engagement_weights(scores) if scores is not None else np.ones(n)
    median_idx = int(np.argmin(np.abs(valence - med)))

    pos = band_shares["positive"] + band_shares["very positive"]
    neg = band_shares["negative"] + band_shares["very negative"]
    neu = band_shares["neutral / mixed"]

    # ---- emotions: mode and mean profile -----------------------------------
    dom_counts = Counter(dominant)
    expressed = expressed_emotions(probs, labels)
    emo_counts = Counter(e for post in expressed for e in post)
    if not emo_counts:                       # nobody clears the threshold: fall back to top labels
        emo_counts = Counter(top_emotion)
    n_emotional = sum(1 for post in expressed if post)
    norm = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-9, None)
    mean_profile = dict(zip(labels, norm.mean(axis=0)))
    ekman_counts = Counter(E.EKMAN_OF.get(d, d) for d in dominant)

    # ---- outliers -----------------------------------------------------------
    low_f, high_f = tukey_fences(valence)
    tukey_low = np.where(valence < low_f)[0]
    tukey_high = np.where(valence > high_f)[0]
    xlow_f, xhigh_f = tukey_fences(valence, k=3.0)
    extreme_low = np.where(valence < xlow_f)[0]
    extreme_high = np.where(valence > xhigh_f)[0]
    mz = modified_z(valence)
    mz_idx = np.where(np.abs(mz) > 3.5)[0]
    rare = []
    for emo, count in dom_counts.items():
        if emo != E.NEUTRAL and count / n < rare_share:
            idx = [i for i, d in enumerate(dominant) if d == emo and intensity[i] >= rare_confidence]
            if idx:
                idx.sort(key=lambda i: -intensity[i])
                rare.append({"emotion": emo, "share": _round(count / n), "indices": idx[:3]})
    rare.sort(key=lambda r: r["share"])
    order = np.argsort(valence)

    return {
        "n": n,
        "verdict": verdict(pos, neg, neu),
        "polarity_shares": {"positive": _round(pos), "negative": _round(neg), "neutral_or_mixed": _round(neu)},
        "valence": {
            "mean": _round(valence.mean()),
            "mean_ci95": [_round(lo_ci), _round(hi_ci)],
            "engagement_weighted_mean": _round(np.average(valence, weights=weights)),
            "median": _round(med),
            "mode_band": band_counts.most_common(1)[0][0],
            "std": _round(valence.std(ddof=1) if n > 1 else 0.0),
            "q1": _round(q1), "q3": _round(q3), "iqr": _round(q3 - q1),
            "min": _round(valence.min()), "max": _round(valence.max()),
            "band_shares": {b: _round(s) for b, s in band_shares.items()},
        },
        "emotion": {
            "mode": dom_counts.most_common(1)[0][0],
            "mode_excluding_neutral": emo_counts.most_common(1)[0][0],
            "median_post_emotion": expressed[median_idx][0] if expressed[median_idx] else E.NEUTRAL,
            "dominant_counts": dict(dom_counts.most_common()),
            "dominant_shares": {k: _round(v / n) for k, v in dom_counts.most_common()},
            "expressed_counts": dict(emo_counts.most_common()),
            "expressed_shares": {k: _round(v / n) for k, v in emo_counts.most_common()},
            "express_threshold": EXPRESS_THRESHOLD,
            "posts_expressing_an_emotion": n_emotional,
            "share_expressing_an_emotion": _round(n_emotional / n),
            "share_neutral": _round(dom_counts.get(E.NEUTRAL, 0) / n),
            "mean_profile": {k: _round(v) for k, v in sorted(mean_profile.items(), key=lambda kv: -kv[1])},
            "ekman_shares": {k: _round(v / n) for k, v in ekman_counts.most_common()},
        },
        "median_post_index": median_idx,
        "outliers": {
            "tukey_fences": [_round(low_f), _round(high_f)],
            "tukey_low": [int(i) for i in tukey_low[np.argsort(valence[tukey_low])]],
            "tukey_high": [int(i) for i in tukey_high[np.argsort(-valence[tukey_high])]],
            "outer_fences": [_round(xlow_f), _round(xhigh_f)],
            "extreme_low": [int(i) for i in extreme_low[np.argsort(valence[extreme_low])]],
            "extreme_high": [int(i) for i in extreme_high[np.argsort(-valence[extreme_high])]],
            "share_outside_inner_fences": _round((len(tukey_low) + len(tukey_high)) / n),
            "modified_z": [int(i) for i in mz_idx[np.argsort(-np.abs(mz[mz_idx]))]],
            "rare_emotions": rare,
            "most_negative": [int(i) for i in order[:n_extremes]],
            "most_positive": [int(i) for i in order[::-1][:n_extremes]],
        },
    }
