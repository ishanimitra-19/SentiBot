"""Collect and score the r/wallstreetbets Daily Discussion Thread.

The threads run to ~10,000 comments a day, so we take a fixed sample: the first
`PER_DAY` comments after each thread opens (about 6 a.m. New York time, before
the market opens). Each comment is scored with FinBERT and aggregated to a
per-ticker daily score weighted by upvotes.

Look-ahead control: only comments posted before 15:30 New York time on day t
feed day t's signal, and that signal is traded from the close of day t to the
close of day t+1.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..config import DATA_DIR
from ..http import FetchError
from ..models.baselines import finbert_scores, vader_scores
from ..sources.reddit import arctic_comments, arctic_posts
from ..stats import engagement_weights
from ..textproc import clean_text
from .tickers import extract_tickers, mentions_election

NY = ZoneInfo("America/New_York")
COMMENTS_CSV = DATA_DIR / "market" / "wsb_comments.csv"
THREADS_CSV = DATA_DIR / "market" / "wsb_threads.csv"
_DAILY = re.compile(r"^Daily Discussion Thread for (\w+ \d{1,2}, \d{4})")
SLICE_HOURS = (0.0,)                 # offsets after the thread opens (about 6 a.m. New York)
PER_DAY = 100                        # comments analysed per day: the first PER_DAY of the thread
CUTOFF = (15, 30)                    # signal uses comments before 15:30 New York time


def find_daily_threads(since: str, until: str, log=print) -> pd.DataFrame:
    """One row per Daily Discussion Thread between two dates."""
    rows = []
    # Month-sized windows keep each archive query small enough to answer quickly.
    edges = pd.date_range(since, until, freq="MS").strftime("%Y-%m-%d").tolist()
    edges = sorted(set([since] + edges + [until]))
    for start, end in zip(edges[:-1], edges[1:]):
        try:
            batch = arctic_posts("wallstreetbets", "Daily Discussion Thread", since=start, until=end,
                                 limit=100, ttl=None, budget=120)
        except FetchError as exc:
            log(f"  thread list {start}..{end} failed: {str(exc)[:60]}")
            continue
        for p in batch:
            m = _DAILY.match(p.get("title") or "")
            if m:
                day = datetime.strptime(m.group(1), "%B %d, %Y").date().isoformat()
                rows.append({"date": day, "thread_id": p["id"], "created_utc": int(p["created_utc"]),
                             "num_comments": p.get("num_comments")})
    if not rows:
        return pd.DataFrame(columns=["date", "thread_id", "created_utc", "num_comments"])
    threads = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    log(f"  found {len(threads)} daily threads")
    return threads


def collect_comments(threads: pd.DataFrame, per_slice: int = 100, path: Path = COMMENTS_CSV,
                     log=print) -> pd.DataFrame:
    """Sample each thread at several times of day. Resumable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    finished = set(done["date"]) if len(done) else set()
    frames = [done] if len(done) else []
    for _, t in threads.iterrows():
        if t.date in finished:
            continue
        rows, failures = [], 0
        for hours in SLICE_HOURS:
            start = int(t.created_utc + hours * 3600)
            try:
                got = arctic_comments(link_id=t.thread_id, since=start, limit=per_slice, sort="asc",
                                      ttl=None, budget=45)
            except FetchError:
                failures += 1
                continue
            for c in got:
                text = clean_text(c.get("body"))
                if len(text.split()) >= 3 and (c.get("author") or "").lower() not in {"automoderator", "visualmod"}:
                    rows.append({"date": t.date, "thread_id": t.thread_id, "id": c.get("id"),
                                 "created_utc": int(c.get("created_utc") or 0),
                                 "score": c.get("score"), "text": text})
        if not rows:
            log(f"  {t.date}: no comments ({failures} failed slices); will retry on the next run")
            continue
        frames.append(pd.DataFrame(rows).drop_duplicates("id"))
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        log(f"  {t.date}: {len(rows)} comments ({failures} failed slices)")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def before_cutoff(created_utc: pd.Series, day: pd.Series) -> pd.Series:
    """True where a comment was posted on its thread's day before the New York cutoff."""
    local = pd.to_datetime(created_utc, unit="s", utc=True).dt.tz_convert(NY)
    same_day = local.dt.strftime("%Y-%m-%d") == day
    minutes = local.dt.hour * 60 + local.dt.minute
    return same_day & (minutes < CUTOFF[0] * 60 + CUTOFF[1])


def score_comments(comments: pd.DataFrame, progress=None) -> pd.DataFrame:
    """Add FinBERT and VADER scores, tickers and the election flag to each comment."""
    df = comments.dropna(subset=["text"]).copy()
    df = df[before_cutoff(df["created_utc"], df["date"])]
    # Same sample on every day, however many slices were collected for it.
    df = df.sort_values("created_utc").groupby("date").head(PER_DAY).sort_values(["date", "created_utc"])
    df = df.reset_index(drop=True)
    texts = df["text"].tolist()
    df["finbert"] = finbert_scores(texts, progress=progress)
    df["vader"] = vader_scores(texts)
    df["tickers"] = [extract_tickers(t) for t in texts]
    df["election"] = [mentions_election(t) for t in texts]
    df["weight"] = engagement_weights(df["score"].tolist())
    return df


def _wmean(values: pd.Series, weights: pd.Series) -> float:
    return float(np.average(values, weights=weights)) if len(values) else float("nan")


def daily_ticker_scores(scored: pd.DataFrame) -> pd.DataFrame:
    """Per-ticker daily sentiment: upvote-weighted mean FinBERT score over mentioning comments."""
    rows = scored.explode("tickers").dropna(subset=["tickers"]).rename(columns={"tickers": "ticker"})
    out = []
    for (day, ticker), g in rows.groupby(["date", "ticker"]):
        out.append({"date": day, "ticker": ticker, "mentions": len(g),
                    "score": _wmean(g["finbert"], g["weight"]),
                    "score_unweighted": float(g["finbert"].mean()),
                    "score_vader": _wmean(g["vader"], g["weight"])})
    return pd.DataFrame(out)


def daily_context(scored: pd.DataFrame) -> pd.DataFrame:
    """Per-day market mood and election context from the same thread."""
    out = []
    for day, g in scored.groupby("date"):
        e = g[g["election"]]
        out.append({"date": day, "n_comments": len(g),
                    "mood": _wmean(g["finbert"], g["weight"]),
                    "election_share": float(g["election"].mean()),
                    "election_sent": _wmean(e["finbert"], e["weight"]) if len(e) else 0.0})
    return pd.DataFrame(out)
