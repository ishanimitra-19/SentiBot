"""Turn headlines and comments into per-candidate and per-race sentiment features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models import EmotionModel, ZeroShot, vader_scores
from .collect import ambiguous_surnames, mentions
from .races import surname


def label_news(news: pd.DataFrame, races: pd.DataFrame, zero: ZeroShot | None = None,
               log=print) -> pd.DataFrame:
    """One row per (headline, candidate named in it), with candidate-targeted sentiment.

    Mirrors Table 2 of the progress report: target candidate, targeted sentiment
    label, numerical score in {-1, 0, +1}, plus the continuous score behind it.
    """
    zero = zero or ZeroShot()
    news = news.dropna(subset=["headline"]).drop_duplicates(subset=["race_id", "headline"])
    ambiguous = ambiguous_surnames(races)
    by_id = races.set_index("race_id")
    rows = []
    for _, n in news.iterrows():
        r = by_id.loc[n.race_id]
        # A GDELT article was retrieved by full name, so a surname in its headline is
        # enough; headlines found by surname search get the stricter ambiguity check.
        strict = getattr(n, "via", "gdelt") != "gdelt"
        for side, name, opp in (("D", r.dem, r.rep), ("R", r.rep, r.dem)):
            if mentions(n.headline, name, state=r.state, opponent=opp, ambiguous=ambiguous, strict=strict):
                rows.append({"race_id": n.race_id, "outlet": n.outlet, "date": n.date,
                             "via": getattr(n, "via", "gdelt"),
                             "headline": n.headline, "url": n.url, "candidate": name, "side": side})
    out = pd.DataFrame(rows)
    if not len(out):
        return out
    out["sentiment"], out["sentiment_score"] = None, np.nan
    for name, idx in out.groupby("candidate").groups.items():
        labels, score = zero.targeted_sentiment(out.loc[idx, "headline"].tolist(), name)
        out.loc[idx, "sentiment"] = labels
        out.loc[idx, "sentiment_score"] = np.round(score, 4)
    out["numeric"] = out["sentiment"].map({"positive": 1, "neutral": 0, "negative": -1})
    out["vader"] = np.round(vader_scores(out["headline"].tolist()), 4)
    log(f"  labelled {len(out)} headline-candidate pairs")
    return out


def label_reddit(reddit: pd.DataFrame, zero: ZeroShot | None = None, log=print) -> pd.DataFrame:
    """Stance toward the named candidate for each Reddit comment, plus its emotion."""
    zero = zero or ZeroShot()
    out = reddit.dropna(subset=["text"]).reset_index(drop=True).copy()
    if not len(out):
        return out
    out["stance"], out["stance_score"] = None, np.nan
    for name, idx in out.groupby("candidate").groups.items():
        labels, score = zero.stance(out.loc[idx, "text"].tolist(), name)
        out.loc[idx, "stance"] = labels
        out.loc[idx, "stance_score"] = np.round(score, 4)
    out["numeric"] = out["stance"].map({"favor": 1, "neither": 0, "against": -1})
    emo = EmotionModel().predict(out["text"].tolist())
    out["top_emotion"], out["valence"] = emo.top_emotion, np.round(emo.valence, 4)
    out["vader"] = np.round(vader_scores(out["text"].tolist()), 4)
    log(f"  labelled {len(out)} comments")
    return out


def _side_means(labelled: pd.DataFrame, value: str, prefix: str) -> pd.DataFrame:
    if not len(labelled):
        return pd.DataFrame(columns=["race_id"])
    g = labelled.groupby(["race_id", "side"])[value].agg(["mean", "count"]).unstack("side")
    out = pd.DataFrame(index=g.index)
    for side in ("D", "R"):
        out[f"{prefix}_mean_{side}"] = g[("mean", side)] if ("mean", side) in g else np.nan
        out[f"{prefix}_n_{side}"] = g[("count", side)].fillna(0) if ("count", side) in g else 0
    out[f"{prefix}_n_D"] = out[f"{prefix}_n_D"].fillna(0)
    out[f"{prefix}_n_R"] = out[f"{prefix}_n_R"].fillna(0)
    # D - R difference in mean sentiment; a side with no mentions counts as neutral (0).
    out[f"{prefix}_diff"] = out[f"{prefix}_mean_D"].fillna(0) - out[f"{prefix}_mean_R"].fillna(0)
    out[f"{prefix}_log_ratio"] = np.log1p(out[f"{prefix}_n_D"]) - np.log1p(out[f"{prefix}_n_R"])
    out[f"{prefix}_n"] = out[f"{prefix}_n_D"] + out[f"{prefix}_n_R"]
    return out.reset_index()


def race_features(races: pd.DataFrame, news_labels: pd.DataFrame, reddit_labels: pd.DataFrame) -> pd.DataFrame:
    """Race-level table: D-minus-R sentiment and mention features from each source."""
    table = races.copy()
    parts = [
        _side_means(news_labels, "numeric", "news"),            # {-1,0,+1} scheme of the progress report
        _side_means(news_labels, "sentiment_score", "newsc"),   # continuous version
        _side_means(news_labels, "vader", "newsv"),             # VADER baseline
        _side_means(reddit_labels, "numeric", "reddit"),
        _side_means(reddit_labels, "stance_score", "redditc"),
        _side_means(reddit_labels, "vader", "redditv"),
    ]
    for part in parts:
        if len(part):
            table = table.merge(part, on="race_id", how="left")
    return table
