"""End-to-end runs for the research modules. Each writes JSON + CSV under results/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, ELECTION_DAY, RESULTS_DIR


def _write(name: str, payload: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


# ---- election + framing -----------------------------------------------------------

def run_election(fast: bool = False, min_mentions: int = 5, log=print) -> dict:
    from .election import collect, features, predict
    from .election.races import load_races
    from .models import ZeroShot

    races = load_races()
    zero = ZeroShot(fast=fast)
    news = collect.load_news()
    reddit = pd.read_csv(collect.REDDIT_CSV) if collect.REDDIT_CSV.exists() else pd.DataFrame(
        columns=["race_id", "candidate", "side", "subreddit", "id", "score", "created_utc", "text"])
    news_labels = features.label_news(news, races, zero, log)
    reddit_labels = features.label_reddit(reddit, zero, log)
    out_dir = RESULTS_DIR / "election"
    out_dir.mkdir(parents=True, exist_ok=True)
    news_labels.to_csv(out_dir / "news_labels.csv", index=False)
    reddit_labels.to_csv(out_dir / "reddit_labels.csv", index=False)
    table = features.race_features(races, news_labels, reddit_labels)
    table.to_csv(out_dir / "race_features.csv", index=False)
    result = predict.run_election_experiments(table, min_mentions=min_mentions)
    result["data"] = {
        "races_in_table": int(len(races)),
        "races_with_news_collected": int(news["race_id"].nunique()),
        "headlines_collected": int(news["headline"].notna().sum()),
        "headlines_by_route": news["via"].value_counts().to_dict(),
        "headline_candidate_pairs": int(len(news_labels)),
        "races_with_reddit_collected": int(reddit["race_id"].nunique()),
        "reddit_comments": int(len(reddit_labels)),
        "min_mentions_per_race": min_mentions,
        "zero_shot_model": zero.model_name,
    }
    _write("election", result)
    return result


def run_framing(fast: bool = False, log=print) -> dict:
    from .election import collect
    from .framing import analysis
    from .models import ZeroShot

    news = collect.load_news()
    framed = analysis.label_frames(news, ZeroShot(fast=fast), log)
    out_dir = RESULTS_DIR / "framing"
    out_dir.mkdir(parents=True, exist_ok=True)
    framed.to_csv(out_dir / "framed_headlines.csv", index=False)
    matched = analysis.matched_races(framed)
    dist = analysis.frame_distribution(matched)
    dist.round(4).to_csv(out_dir / "frame_distribution.csv")
    result = analysis.compare_outlets(matched)
    result["headlines_framed"] = int(len(framed))
    result["headlines_in_matched_races"] = int(len(matched))
    # Keep the JSON readable: only outlets with enough headlines to compare (the CSV has all of them).
    big = set(result.get("headlines_per_outlet", {}))
    result["distribution"] = {o: {f: round(float(v), 4) for f, v in row.items() if v > 0}
                              for o, row in dist.iterrows() if o in big}
    _write("framing", result)
    return result


# ---- market -------------------------------------------------------------------------

def run_market(cost_bps: float = 0.0, log=print) -> dict:
    from .market import backtest, prices as px, wsb
    from .market.tickers import UNIVERSE

    comments = pd.read_csv(wsb.COMMENTS_CSV)
    scored = wsb.score_comments(comments)
    tick = wsb.daily_ticker_scores(scored)
    ctx = wsb.daily_context(scored)
    out_dir = RESULTS_DIR / "market"
    out_dir.mkdir(parents=True, exist_ok=True)
    tick.to_csv(out_dir / "daily_ticker_scores.csv", index=False)
    ctx.to_csv(out_dir / "daily_context.csv", index=False)
    since, until = comments["date"].min(), comments["date"].max()
    prices = px.fetch_prices(sorted(UNIVERSE), since, str(pd.Timestamp(until) + pd.Timedelta(days=6))[:10], log=log)
    panel = backtest.build_panel(tick, ctx, prices, ELECTION_DAY)
    panel.to_csv(out_dir / "panel.csv", index=False)
    result = backtest.run_backtest(panel, prices, cost_bps=cost_bps)
    mentions = scored.explode("tickers").dropna(subset=["tickers"])
    result["data"] = {
        "thread_days": int(comments["date"].nunique()),
        "comments_collected": int(len(comments)),
        "comments_before_cutoff": int(len(scored)),
        "comments_naming_a_ticker": int(scored["tickers"].map(bool).sum()),
        "comments_mentioning_election": int(scored["election"].sum()),
        "top_tickers": mentions["tickers"].value_counts().head(10).to_dict(),
        "date_range": [since, until],
    }
    _write("market", result)
    return result


# ---- evaluation -------------------------------------------------------------------

def run_goemotions_eval(limit: int | None = None) -> dict:
    from .evaluation import goemotions

    result = goemotions.evaluate(limit)
    _write("goemotions_eval", result)
    return result


def make_annotation_sample(n: int = 100) -> Path:
    """Sample labelled election items for the two human annotators."""
    from .evaluation import annotation

    frames = []
    news = RESULTS_DIR / "election" / "news_labels.csv"
    reddit = RESULTS_DIR / "election" / "reddit_labels.csv"
    framed = RESULTS_DIR / "framing" / "framed_headlines.csv"
    if news.exists():
        n_df = pd.read_csv(news)
        part = pd.DataFrame({"source": "news", "target": n_df["candidate"], "text": n_df["headline"],
                             "model_sentiment": n_df["sentiment"]})
        if framed.exists():
            fr = pd.read_csv(framed).drop_duplicates("headline").set_index("headline")["primary_frame"]
            part["model_frame"] = part["text"].map(fr)
        frames.append(part)
    if reddit.exists():
        r_df = pd.read_csv(reddit)
        frames.append(pd.DataFrame({"source": "reddit", "target": r_df["candidate"], "text": r_df["text"],
                                    "model_stance": r_df["stance"]}))
    if not frames:
        raise FileNotFoundError("Run `sentibot election run` (and `framing run`) first.")
    return annotation.sample(pd.concat(frames, ignore_index=True), n=n)
