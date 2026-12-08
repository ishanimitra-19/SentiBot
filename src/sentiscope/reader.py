"""The general sentiment reader: query -> posts -> emotions -> statistics."""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import RESULTS_DIR
from .http import FetchError
from .models import EmotionModel, ZeroShot, vader_scores
from .models import emotions as E
from .schema import Post
from .sources import DEFAULT_SOURCES, SOURCES, SourceUnavailable, get_source
from .stats import EXPRESS_THRESHOLD, expressed_emotions, summarize
from .textproc import preprocess, search_string

# progress(message, fraction, done=False). An in-progress message says what is
# happening right now ("Reading Reddit posts…"); a done message records a finished
# step ("Reddit: 164 posts"). Always called from the main thread.
Progress = Callable[..., None]

# What each source is doing while we wait on it.
WORKING_ON = {
    "reddit": "Reading Reddit posts",
    "bluesky": "Scanning Bluesky",
    "hackernews": "Skimming Hacker News",
    "news": "Pulling news headlines",
    "x": "Searching X",
}


@dataclass
class ReadResult:
    query: str
    params: dict
    frame: pd.DataFrame
    summary: dict
    dropped: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    fetched: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_json(self) -> dict:
        return {"query": self.query, "params": self.params, "summary": self.summary,
                "fetched_per_source": self.fetched, "dropped": self.dropped,
                "notes": self.notes, "seconds": round(self.seconds, 1)}

    def save(self, out_dir: Path | None = None) -> Path:
        slug = re.sub(r"[^a-z0-9]+", "-", self.query.lower()).strip("-")[:40] or "query"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        out = Path(out_dir) if out_dir else RESULTS_DIR / "reads" / f"{slug}-{stamp}"
        out.mkdir(parents=True, exist_ok=True)
        self.frame.to_csv(out / "posts.csv", index=False)
        (out / "summary.json").write_text(json.dumps(self.to_json(), indent=2, default=str))
        (out / "summary.md").write_text(self.to_markdown())
        return out

    def exemplar(self, i: int, width: int = 220) -> str:
        row = self.frame.iloc[i]
        text = row["text"] if len(row["text"]) <= width else row["text"][: width - 1] + "…"
        return (f"[{row['source']}, {row['top_emotion']}, valence {row['valence']:+.2f}] {text}")

    def to_markdown(self) -> str:
        s = self.summary
        if not s.get("n"):
            return f"# {self.query}\n\nNo usable posts were found."
        v, e, o = s["valence"], s["emotion"], s["outliers"]
        ps = s["polarity_shares"]
        lines = [
            f"# Sentiment read: {self.query}", "",
            f"**{s['n']} posts** from {', '.join(f'{k} ({n})' for k, n in s['by_source_counts'].items())}.",
            "", f"**Verdict: {s['verdict']}.** "
            f"{ps['negative']:.0%} negative, {ps['positive']:.0%} positive, "
            f"{ps['neutral_or_mixed']:.0%} neutral or mixed.", "",
            "| Statistic | Value |", "| --- | --- |",
            f"| Mode (emotion expressed by most posts) | {e['mode_excluding_neutral']} "
            f"({e['expressed_counts'][e['mode_excluding_neutral']]} posts) |",
            f"| Mode of single strongest label, neutral included | {e['mode']} |",
            f"| Posts expressing any emotion | {e['posts_expressing_an_emotion']} "
            f"({e['share_expressing_an_emotion']:.0%}) |",
            f"| Median valence | {v['median']:+.3f} (median post expresses: {e['median_post_emotion']}) |",
            f"| Mean valence | {v['mean']:+.3f} (95% CI {v['mean_ci95'][0]:+.3f} to {v['mean_ci95'][1]:+.3f}) |",
            f"| Engagement-weighted mean | {v['engagement_weighted_mean']:+.3f} |",
            f"| Most common valence band | {v['mode_band']} |",
            f"| Spread | SD {v['std']:.3f}, IQR {v['iqr']:.3f} |", "",
            f"## Emotions expressed (probability at least {e['express_threshold']})", "",
            "| Emotion | Posts | Share of all posts |", "| --- | --- | --- |",
        ]
        lines += [f"| {k} | {n} | {n / s['n']:.0%} |" for k, n in list(e["expressed_counts"].items())[:12]]
        lines += ["", "## Outliers", "",
                  f"Tukey inner fences on valence (1.5 x IQR): {o['tukey_fences'][0]:+.2f} to "
                  f"{o['tukey_fences'][1]:+.2f}; {len(o['tukey_low'])} mild outliers below, "
                  f"{len(o['tukey_high'])} above. Outer fences (3 x IQR): {o['outer_fences'][0]:+.2f} to "
                  f"{o['outer_fences'][1]:+.2f}; {len(o['extreme_low'])} extreme outliers below, "
                  f"{len(o['extreme_high'])} above.", ""]
        for name, key in (("Low outliers", "tukey_low"), ("High outliers", "tukey_high")):
            if o[key]:
                lines += [f"**{name}**", ""] + [f"- {self.exemplar(i)}" for i in o[key][:5]] + [""]
        for r in o["rare_emotions"][:5]:
            lines += [f"**Rare emotion: {r['emotion']} ({r['share']:.1%} of posts)**", ""]
            lines += [f"- {self.exemplar(i)}" for i in r["indices"]] + [""]
        lines += ["**Most negative posts**", ""] + [f"- {self.exemplar(i)}" for i in o["most_negative"]]
        lines += ["", "**Most positive posts**", ""] + [f"- {self.exemplar(i)}" for i in o["most_positive"]]
        if "stance" in s:
            st = s["stance"]
            lines += ["", "## Stance toward the topic", "",
                      f"{st['shares'].get('favor', 0):.0%} favor, {st['shares'].get('against', 0):.0%} against, "
                      f"{st['shares'].get('neither', 0):.0%} neither "
                      f"(net {st['net']:+.2f}; scored on {st['n']} posts)."]
        if self.notes:
            lines += ["", "## Notes", ""] + [f"- {n}" for n in self.notes]
        return "\n".join(lines) + "\n"


AUTO_LIMIT = 200          # most recent posts requested from each source


def plain_reason(error: Exception | str) -> str:
    """Turn a raw fetch error into one short sentence a user can read."""
    text = str(error)
    code = re.search(r"HTTP (\d{3})", text)
    if code:
        meaning = {"401": "it rejected the credentials", "403": "it refused the request",
                   "429": "it is rate-limiting requests right now"}.get(code.group(1), "it returned an error")
        return f"{meaning} (HTTP {code.group(1)})"
    if "timeout" in text.lower() or "timed out" in text.lower() or "time budget" in text.lower():
        return "it took too long to answer"
    text = re.sub(r"<[^>]+>|\\n", " ", text)
    return " ".join(text.split())[:140]


@dataclass
class Plan:
    """What the backend decided to do for a query, so the user only types the phrase."""
    sources: list[str]
    limit_per_source: int = AUTO_LIMIT
    since: str | None = None
    until: str | None = None
    stance: bool = False
    skipped: dict[str, str] = field(default_factory=dict)   # source label -> why it is left out
    x_cost_estimate: float = 0.0
    x_max_posts: int = 0

    def describe(self) -> str:
        labels = [get_source(n).label for n in self.sources]
        text = f"Plan: the {self.limit_per_source} most recent posts from each of " + ", ".join(labels)
        if self.x_cost_estimate:
            text += f" (X is billed, so it is capped at {self.x_max_posts} posts: up to ${self.x_cost_estimate:.2f})"
        return text


def auto_plan(query: str) -> Plan:
    """Choose sources, sample size and time window for a query.

    * Sources: every source that can be used right now. X joins automatically
      once credentials are in .env, unless X_AUTO=off.
    * Sample: the AUTO_LIMIT most recent posts per source (X is capped by X_MAX_POSTS).
    * Time window: none is imposed. Each source returns its newest posts first, so
      a busy topic is read over the last hours and a quiet one over the last months;
      the period actually covered is reported with the results.
    * Stance: off. It is experimental and slow, so it stays an explicit opt-in.
    """
    from .config import env

    plan = Plan(sources=[])
    for name in SOURCES:
        src = get_source(name)
        ok, why = src.available()
        if name == "x" and ok and (env("X_AUTO", "on") or "on").lower() in {"off", "0", "false", "no"}:
            ok, why = False, "turned off with X_AUTO=off in .env"
        if ok:
            plan.sources.append(name)
            if name == "x":
                plan.x_cost_estimate = src.estimate_cost(plan.limit_per_source)
                plan.x_max_posts = min(plan.limit_per_source, src.max_posts)
        elif name != "x":
            plan.skipped[src.label] = why
    return plan


def collect(query: str, sources: list[str], limit_per_source: int, since: str | None,
            until: str | None, progress: Progress | None = None, source_budget: float = 90.0,
            subreddits: list[str] | None = None) -> tuple[list[Post], dict[str, int], list[str]]:
    """Fetch from every source in parallel. A failing or slow source is noted, not fatal."""
    notes: list[str] = []
    fetched: dict[str, int] = {}
    posts: list[Post] = []

    def run(name: str):
        src = get_source(name)
        if name == "reddit" and subreddits:
            src.subreddits = [s.strip().removeprefix("r/") for s in subreddits if s.strip()]
        ok, why = src.available()
        if not ok:
            return name, [], [f"{src.label} skipped: {why}"]
        try:
            got = src.search(query, limit=limit_per_source, since=since, until=until)
            return name, got, [f"{src.label}: {n}" for n in getattr(src, "notes", [])]
        except SourceUnavailable as exc:
            return name, [], [f"{src.label} skipped: {exc}"]
        except FetchError as exc:
            return name, [], [f"{src.label} skipped: {plain_reason(exc)}"]

    def in_flight(names: list[str]) -> str:
        return " · ".join(WORKING_ON.get(n, f"Reading {n}") for n in names) + "…"

    pool = ThreadPoolExecutor(max_workers=max(1, len(sources)))
    futures = {pool.submit(run, name): name for name in sources}
    waiting = list(sources)
    results: dict[str, tuple[list[Post], list[str]]] = {}
    if progress:
        progress(in_flight(waiting), 0.02)
    try:
        for future in as_completed(futures, timeout=source_budget):
            name = futures[future]
            _, got, src_notes = future.result()
            results[name] = (got, src_notes)
            waiting.remove(name)
            if progress:
                label = get_source(name).label
                skipped = next((n for n in src_notes if "skipped" in n), None)
                frac = 0.4 * len(results) / len(sources)
                progress(skipped or f"{label}: found {len(got)} posts", frac, done=True)
                if waiting:
                    progress(in_flight(waiting), frac)
    except FutureTimeout:
        for name in waiting:
            results[name] = ([], [f"{get_source(name).label} skipped: no answer within {source_budget:.0f} seconds."])
            if progress:
                progress(results[name][1][0], 0.4, done=True)
    for name in sources:                       # keep the caller's source order
        got, src_notes = results[name]
        posts += got
        fetched[name] = len(got)
        notes += src_notes
    pool.shutdown(wait=False, cancel_futures=True)
    return posts, fetched, notes


def analyse(posts: list[Post], query: str, *, stance: bool = False, fast: bool = False,
            max_stance: int = 300, progress: Progress | None = None) -> tuple[pd.DataFrame, dict]:
    """Label posts with the emotion model (and optionally stance) and summarise."""
    texts = [p.text for p in posts]
    if progress and texts:
        progress("Waking up the emotion model…", 0.46)
    out = EmotionModel().predict(
        texts, progress=(lambda d, n: progress(
            f"Reading the emotion in each post… {d} of {n}", 0.46 + 0.32 * d / max(n, 1)))
        if progress else None)
    if progress and texts:
        progress(f"Labelled {len(texts)} posts with 27 emotions", 0.78, done=True)
    frame = pd.DataFrame([{
        "id": p.id, "source": p.source, "kind": p.kind, "community": p.community,
        "author": p.author, "created_at": p.created_at, "score": p.score, "url": p.url,
        "title": p.title, "text": p.text,
    } for p in posts])
    if not len(frame):
        return frame, {"n": 0}
    frame["dominant"] = out.dominant
    frame["top_emotion"] = out.top_emotion
    frame["intensity"] = np.round(out.intensity, 4)
    frame["valence"] = np.round(out.valence, 4)
    frame["band"] = [E.band(v) for v in out.valence]
    frame["ekman"] = [E.EKMAN_OF.get(d, d) for d in out.dominant]
    frame["emotions"] = [", ".join(e) for e in expressed_emotions(out.probs, out.labels)]
    frame["vader"] = np.round(vader_scores(texts), 4)
    for j, label in enumerate(out.labels):
        frame[f"p_{label}"] = np.round(out.probs[:, j], 4)

    if progress:
        progress("Crunching the mean, median, mode and outliers…", 0.8)
    summary = summarize(out.valence, out.dominant, out.top_emotion, out.intensity, out.probs,
                        out.labels, scores=frame["score"].tolist())
    summary["by_source_counts"] = frame["source"].value_counts().to_dict()
    summary["by_source"] = {
        src: {"n": int(len(g)), "mean_valence": round(float(g["valence"].mean()), 4),
              "median_valence": round(float(g["valence"].median()), 4),
              "mode_emotion": (g.loc[g["intensity"] >= EXPRESS_THRESHOLD, "top_emotion"].mode().iloc[0]
                               if (g["intensity"] >= EXPRESS_THRESHOLD).any() else E.NEUTRAL),
              "share_negative": round(float((g["valence"] < -0.2).mean()), 4),
              "share_positive": round(float((g["valence"] > 0.2).mean()), 4)}
        for src, g in frame.groupby("source")}

    # Agreement with the lexicon baseline (VADER), on the sign of the score.
    model_sign = np.sign(np.where(np.abs(out.valence) <= 0.2, 0, out.valence))
    vader_sign = np.sign(np.where(np.abs(frame["vader"]) < 0.05, 0, frame["vader"]))
    both = (model_sign != 0) & (vader_sign != 0)
    summary["baseline"] = {
        "vader_mean": round(float(frame["vader"].mean()), 4),
        "vader_median": round(float(frame["vader"].median()), 4),
        "pearson_r_valence_vs_vader": round(float(np.corrcoef(out.valence, frame["vader"])[0, 1]), 4)
        if len(frame) > 2 and frame["vader"].std() > 0 and out.valence.std() > 0 else None,
        "sign_agreement_when_both_take_a_side": round(float((model_sign[both] == vader_sign[both]).mean()), 4)
        if both.any() else None,
        "n_both_take_a_side": int(both.sum()),
    }

    dated = frame.dropna(subset=["created_at"]).copy()
    if len(dated):
        stamps = pd.to_datetime(dated["created_at"], utc=True)
        summary["period"] = {"from": stamps.min().strftime("%Y-%m-%d"), "to": stamps.max().strftime("%Y-%m-%d"),
                             "days": int((stamps.max() - stamps.min()).days) + 1}
        dated["day"] = pd.to_datetime(dated["created_at"], utc=True).dt.strftime("%Y-%m-%d")
        daily = dated.groupby("day")["valence"].agg(["mean", "count"]).reset_index()
        summary["timeline"] = [{"day": r.day, "mean_valence": round(float(r["mean"]), 4), "n": int(r["count"])}
                               for _, r in daily.iterrows()]

    if stance:
        if progress:
            progress("Working out who is for and who is against…", 0.84)
        target = search_string(query)
        # Stance is the slow step, so score a seeded random sample when over the cap.
        order = frame.index if len(frame) <= max_stance else \
            frame.sample(n=max_stance, random_state=0).index.sort_values()
        labels, score = ZeroShot(fast=fast).stance([texts[i] for i in order], target)
        frame["stance"] = None
        frame["stance_score"] = np.nan
        frame.loc[order, "stance"] = labels
        frame.loc[order, "stance_score"] = np.round(score, 4)
        counts = pd.Series(labels).value_counts(normalize=True)
        if progress:
            progress(f"Scored stance on {len(order)} posts", 0.97, done=True)
        summary["stance"] = {
            "target": target, "n": int(len(order)),
            "shares": {k: round(float(v), 4) for k, v in counts.items()},
            "net": round(float(counts.get("favor", 0) - counts.get("against", 0)), 4),
            "mean_score": round(float(np.mean(score)), 4),
            "median_score": round(float(np.median(score)), 4),
        }
    return frame, summary


def read(query: str, sources: list[str] | None = None, *, limit_per_source: int = 150,
         since: str | None = None, until: str | None = None, stance: bool = False,
         fast: bool = False, subreddits: list[str] | None = None,
         progress: Progress | None = None) -> ReadResult:
    """Run the whole reader for one query.

    With no `sources` given, the backend plans the run itself (see `auto_plan`):
    the caller only supplies the phrase.
    """
    start = time.time()
    plan_note = None
    if not sources:
        plan = auto_plan(query)
        sources = plan.sources or DEFAULT_SOURCES
        limit_per_source = plan.limit_per_source
        plan_note = plan.describe()
        if progress:
            progress(plan_note, 0.01, done=True)
    raw, fetched, notes = collect(query, sources, limit_per_source, since, until, progress,
                                  subreddits=subreddits)
    if plan_note:
        notes.insert(0, plan_note)
    if fetched.get("x"):
        from .sources.x import XSource
        price = XSource().cost_per_post
        notes.append(f"X returned {fetched['x']} posts, about ${fetched['x'] * price:.2f} at ${price} a post. "
                     "The same search repeated within a day is served from cache and not billed again.")
    if progress:
        progress("Tossing out bots, duplicates and off-topic posts…", 0.42)
    posts, dropped = preprocess(raw, query)
    if progress:
        progress(f"Kept {len(posts)} of {len(raw)} posts after cleaning", 0.45, done=True)
    frame, summary = analyse(posts, query, stance=stance, fast=fast, progress=progress)
    if progress:
        progress("Done", 1.0, done=True)
    params = {"sources": sources, "subreddits": subreddits, "limit_per_source": limit_per_source, "since": since,
              "until": until, "stance": stance, "fast": fast,
              "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return ReadResult(query, params, frame, summary, dropped, notes, fetched, time.time() - start)
