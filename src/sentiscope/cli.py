"""Command-line interface.

    sentibot read "mamdani"                    general emotion read for any word or sentence
    sentibot read "AI" --stance --sources reddit hackernews
    sentibot app                               open the web app
    sentibot election races|collect|run        election experiments
    sentibot framing run                       outlet framing comparison
    sentibot market collect|run                r/wallstreetbets signal and backtest
    sentibot eval goemotions                   emotion-model evaluation
    sentibot annotate sample|score             human annotation workflow
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from .config import ELECTION_WINDOW, ROOT
from .sources import DEFAULT_SOURCES, SOURCES


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _show_progress(message: str, fraction: float, done: bool = False) -> None:
    """Live status line: finished steps stay on screen, the current step overwrites itself."""
    line = f"[{fraction:4.0%}] {'✓ ' if done else ''}{message}"
    print(f"\r{line:<100}", end="\n" if done else "", file=sys.stderr, flush=True)


def cmd_read(a) -> None:
    from .reader import read

    # With no --sources, the backend plans the run itself (all usable sources, most recent posts).
    result = read(a.query, a.sources, limit_per_source=a.limit, since=a.since, until=a.until,
                  stance=a.stance, fast=a.fast, subreddits=a.subreddits,
                  progress=None if a.quiet else _show_progress)
    print(result.to_markdown())
    if not a.no_save:
        print(f"Saved to {result.save()}")


def cmd_app(a) -> None:
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py")], check=False)


def cmd_election(a) -> None:
    from .election import collect, races

    if a.action == "races":
        table = races.build_races()
        print(table[["race_id", "dem", "rep", "margin", "winner", "prior_margin"]].to_string())
        print(f"Saved {len(table)} races to {races.save_races(table)}")
    elif a.action == "collect":
        table = races.load_races()
        if a.office:
            table = table[table["office"] == a.office]
        if a.what in ("news", "all"):
            collect.collect_news(table, a.since, a.until)
        if a.what in ("posted", "all"):
            collect.collect_posted_headlines(table, a.since)
        if a.what in ("reddit", "all"):
            import pandas as pd
            posted = pd.read_csv(collect.POSTED_CSV) if collect.POSTED_CSV.exists() else \
                collect.collect_posted_headlines(table, a.since)
            collect.collect_thread_comments(table, posted)
    else:
        from .pipelines import run_election
        _print(run_election(fast=a.fast, min_mentions=a.min_mentions))


def cmd_framing(a) -> None:
    from .pipelines import run_framing
    _print(run_framing(fast=a.fast))


def cmd_market(a) -> None:
    if a.action == "collect":
        from .market import wsb
        threads = wsb.find_daily_threads(a.since, a.until)
        threads.to_csv(wsb.THREADS_CSV, index=False)
        wsb.collect_comments(threads)
    else:
        from .pipelines import run_market
        result = run_market(cost_bps=a.cost_bps)
        result.pop("daily_test_returns", None)
        _print(result)


def cmd_eval(a) -> None:
    from .pipelines import run_goemotions_eval
    _print(run_goemotions_eval(a.limit))


def cmd_annotate(a) -> None:
    if a.action == "sample":
        from .pipelines import make_annotation_sample
        print(f"Annotation sheet written to {make_annotation_sample(a.n)}")
    else:
        from .evaluation.annotation import score
        _print(score())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sentibot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("read", help="emotion read for any word or sentence")
    r.add_argument("query")
    r.add_argument("--sources", nargs="+", choices=sorted(SOURCES),
                   help="default: every source that can be used, chosen automatically")
    r.add_argument("--subreddits", nargs="+", help="subreddits to search for fresh threads (e.g. nyc politics)")
    r.add_argument("--limit", type=int, default=150, help="posts to request per source")
    r.add_argument("--since", help="YYYY-MM-DD")
    r.add_argument("--until", help="YYYY-MM-DD")
    r.add_argument("--stance", action="store_true", help="also score support/opposition toward the topic")
    r.add_argument("--fast", action="store_true", help="use the small zero-shot model")
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--no-save", action="store_true")
    r.set_defaults(func=cmd_read)

    sub.add_parser("app", help="open the web app").set_defaults(func=cmd_app)

    e = sub.add_parser("election", help="election experiments")
    e.add_argument("action", choices=["races", "collect", "run"])
    e.add_argument("--what", choices=["news", "posted", "reddit", "all"], default="all",
                   help="news = GDELT headlines; posted = headlines posted to r/politics; "
                        "reddit = comments under those posts")
    e.add_argument("--office", choices=["Senate", "Governor"])
    e.add_argument("--since", default=ELECTION_WINDOW[0])
    e.add_argument("--until", default=ELECTION_WINDOW[1])
    e.add_argument("--min-mentions", type=int, default=5)
    e.add_argument("--fast", action="store_true")
    e.set_defaults(func=cmd_election)

    f = sub.add_parser("framing", help="outlet framing comparison")
    f.add_argument("action", choices=["run"])
    f.add_argument("--fast", action="store_true")
    f.set_defaults(func=cmd_framing)

    m = sub.add_parser("market", help="r/wallstreetbets signal and backtest")
    m.add_argument("action", choices=["collect", "run"])
    m.add_argument("--since", default="2026-08-03")
    m.add_argument("--until", default="2026-12-05")
    m.add_argument("--cost-bps", type=float, default=0.0)
    m.set_defaults(func=cmd_market)

    v = sub.add_parser("eval", help="model evaluation")
    v.add_argument("action", choices=["goemotions"])
    v.add_argument("--limit", type=int)
    v.set_defaults(func=cmd_eval)

    n = sub.add_parser("annotate", help="human annotation workflow")
    n.add_argument("action", choices=["sample", "score"])
    n.add_argument("--n", type=int, default=100)
    n.set_defaults(func=cmd_annotate)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
