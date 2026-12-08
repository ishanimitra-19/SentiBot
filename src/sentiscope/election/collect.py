"""Collect pre-election text for every race: news headlines and Reddit comments.

Both collectors are resumable: finished races are kept on disk and skipped on
the next run, and every HTTP response is cached, so a run interrupted by a rate
limit just continues where it stopped.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

from ..config import DATA_DIR, ELECTION_WINDOW, NEWS_OUTLETS
from ..http import FetchError
from ..sources.gdelt import fetch_headlines
from ..sources.reddit import arctic_comments, arctic_posts
from ..textproc import clean_text, fingerprint
from .races import surname

NEWS_CSV = DATA_DIR / "election" / "news.csv"
REDDIT_CSV = DATA_DIR / "election" / "reddit.csv"
POSTED_CSV = DATA_DIR / "election" / "posted_headlines.csv"

OUTLET_NAMES = {
    "apnews.com": "AP News", "cnn.com": "CNN", "foxnews.com": "Fox News", "nbcnews.com": "NBC News",
    "reuters.com": "Reuters", "thehill.com": "The Hill", "politico.com": "Politico",
    "theguardian.com": "The Guardian", "nytimes.com": "New York Times", "washingtonpost.com": "Washington Post",
    "newsweek.com": "Newsweek", "axios.com": "Axios", "cbsnews.com": "CBS News", "abcnews.go.com": "ABC News",
    "abcnews.com": "ABC News", "npr.org": "NPR", "msnbc.com": "MSNBC", "ms.now": "MS NOW",
    "huffpost.com": "HuffPost", "thedailybeast.com": "Daily Beast", "rollingstone.com": "Rolling Stone",
    "independent.co.uk": "The Independent", "usatoday.com": "USA Today", "bloomberg.com": "Bloomberg",
    "wsj.com": "Wall Street Journal", "salon.com": "Salon", "motherjones.com": "Mother Jones",
    "newrepublic.com": "The New Republic", "rawstory.com": "Raw Story", "commondreams.org": "Common Dreams",
}


def outlet_of(url: str | None) -> tuple[str | None, str | None]:
    """(outlet name, domain) for an article URL."""
    m = re.match(r"https?://(?:www\.|amp\.|edition\.)?([^/]+)", url or "")
    if not m:
        return None, None
    domain = m.group(1).lower()
    return OUTLET_NAMES.get(domain, domain), domain

# Surnames that are also everyday words or very common names. A bare match is
# not enough for these; the text must also name the state, the opponent or the
# candidate's first name.
COMMON = {"love", "reed", "hull", "block", "sand", "green", "scott", "ford", "little", "cox",
          "byrd", "marx", "jackson", "jones", "moore", "brown", "smith", "graham", "collins",
          "rogers", "james", "johnson", "wilson", "davis", "thomas", "charles", "anderson",
          "murphy", "booker", "warner", "king", "young", "white", "hill", "walz", "lee",
          "cooper", "barr", "katz", "tracy", "ahlers", "wess", "hern", "marker", "bailey"}


def _word(term: str) -> re.Pattern:
    return re.compile(rf"(?<![A-Za-z]){re.escape(term)}(?:'s|’s)?(?![A-Za-z])")


def ambiguous_surnames(races: pd.DataFrame) -> set[str]:
    counts = Counter(surname(n).lower() for n in list(races["dem"]) + list(races["rep"]))
    return {s for s, c in counts.items() if c > 1} | COMMON


def mentions(text: str, name: str, *, state: str, opponent: str, ambiguous: set[str],
             strict: bool = True) -> bool:
    """Does `text` refer to candidate `name`?"""
    sur = surname(name)
    if not _word(sur).search(text):
        return False
    if not strict or sur.lower() not in ambiguous:
        return True
    first = name.split()[0]
    return any(_word(t).search(text) for t in (first, state, surname(opponent)))


def collect_news(races: pd.DataFrame, since: str = ELECTION_WINDOW[0], until: str = ELECTION_WINDOW[1],
                 outlets: dict[str, str] = NEWS_OUTLETS, path: Path = NEWS_CSV,
                 budget: float = 160, log=print) -> pd.DataFrame:
    """Headlines from the chosen outlets whose article names either candidate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    finished = set(done["race_id"]) if len(done) else set()
    domain_to_outlet = {d: o for o, d in outlets.items()}
    domains = " OR ".join(f"domainis:{d}" for d in outlets.values())
    frames = [done] if len(done) else []
    for _, r in races.iterrows():
        if r.race_id in finished:
            continue
        query = f'("{r.dem}" OR "{r.rep}") sourcelang:english ({domains})'
        try:
            posts = fetch_headlines(query, since=since, until=until, limit=250, ttl=None,
                                    budget=budget, timeout=75)
        except FetchError as exc:
            log(f"  {r.race_id}: GDELT failed ({str(exc)[:80]}); will retry on the next run")
            continue
        rows = [{"race_id": r.race_id, "outlet": domain_to_outlet.get(p.community, p.community),
                 "domain": p.community, "date": p.created_at.date().isoformat() if p.created_at else None,
                 "headline": p.text, "url": p.url} for p in posts]
        # A marker row keeps races with zero coverage from being re-fetched.
        rows = rows or [{"race_id": r.race_id, "outlet": None, "domain": None, "date": None,
                         "headline": None, "url": None}]
        frames.append(pd.DataFrame(rows))
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        log(f"  {r.race_id}: {len(posts)} headlines")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def collect_reddit(races: pd.DataFrame, since: str = ELECTION_WINDOW[0], until: str = "2026-11-03",
                   subreddits: tuple[str, ...] = ("politics",), per_candidate: int = 100,
                   path: Path = REDDIT_CSV, budget: float = 40, log=print) -> pd.DataFrame:
    """Reddit comments in the political subreddits that name a candidate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    finished = set(zip(done["race_id"], done["candidate"])) if len(done) else set()
    ambiguous = ambiguous_surnames(races)
    frames = [done] if len(done) else []
    for _, r in races.iterrows():
        for side, name, opponent in (("D", r.dem, r.rep), ("R", r.rep, r.dem)):
            if (r.race_id, name) in finished:
                continue
            sur = surname(name)
            term = name if sur.lower() in ambiguous else sur
            rows, failed = [], False
            for sub in subreddits:
                try:
                    got = arctic_comments(subreddit=sub, body=term, since=since, until=until,
                                          limit=per_candidate, ttl=None, budget=budget)
                except FetchError:
                    failed = True
                    continue
                for c in got:
                    text = clean_text(c.get("body"))
                    if len(text.split()) < 4 or not mentions(
                            text, name, state=r.state, opponent=opponent, ambiguous=ambiguous):
                        continue
                    rows.append({"race_id": r.race_id, "candidate": name, "side": side,
                                 "subreddit": sub, "id": c.get("id"), "score": c.get("score"),
                                 "created_utc": c.get("created_utc"), "text": text})
            if failed and not rows:
                log(f"  {r.race_id} {name}: archive timed out; will retry on the next run")
                continue
            seen, unique = set(), []
            for row in rows:
                fp = fingerprint(row["text"])
                if fp not in seen:
                    seen.add(fp)
                    unique.append(row)
            unique = unique or [{"race_id": r.race_id, "candidate": name, "side": side,
                                 "subreddit": None, "id": None, "score": None,
                                 "created_utc": None, "text": None}]
            frames.append(pd.DataFrame(unique))
            pd.concat(frames, ignore_index=True).to_csv(path, index=False)
            log(f"  {r.race_id} {name}: {len(rows)} comments")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def collect_posted_headlines(races: pd.DataFrame, since: str = ELECTION_WINDOW[0], until: str = "2026-11-03",
                             subreddit: str = "politics", path: Path = POSTED_CSV, budget: float = 40,
                             log=print) -> pd.DataFrame:
    """News headlines that name a candidate, as posted to r/politics.

    r/politics requires a post's title to be the article's own headline and
    links to the article, so its submissions are a second route to headlines by
    outlet when GDELT is unavailable. The sample is what Redditors chose to
    post, which skews toward outlets and stories that community favours.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    finished = set(zip(done["race_id"], done["searched_for"])) if len(done) else set()
    ambiguous = ambiguous_surnames(races)
    frames = [done] if len(done) else []
    for _, r in races.iterrows():
        for name, opponent in ((r.dem, r.rep), (r.rep, r.dem)):
            if (r.race_id, name) in finished:
                continue
            sur = surname(name)
            term = name if sur.lower() in ambiguous else sur
            try:
                got = arctic_posts(subreddit, term, since=since, until=until, limit=100, ttl=None, budget=budget)
            except FetchError:
                log(f"  {r.race_id} {name}: archive timed out; will retry on the next run")
                continue
            rows = []
            for p in got:
                title = " ".join((p.get("title") or "").split())
                outlet, domain = outlet_of(p.get("url"))
                if not domain or "reddit.com" in domain or "redd.it" in domain:
                    continue      # self posts are not news headlines
                if not mentions(title, name, state=r.state, opponent=opponent, ambiguous=ambiguous):
                    continue
                rows.append({"race_id": r.race_id, "searched_for": name, "outlet": outlet, "domain": domain,
                             "date": pd.Timestamp(int(p["created_utc"]), unit="s").date().isoformat(),
                             "headline": title, "url": p.get("url"), "post_id": p.get("id"),
                             "score": p.get("score"), "num_comments": p.get("num_comments")})
            rows = rows or [{"race_id": r.race_id, "searched_for": name, "outlet": None, "domain": None,
                             "date": None, "headline": None, "url": None, "post_id": None,
                             "score": None, "num_comments": None}]
            frames.append(pd.DataFrame(rows))
            pd.concat(frames, ignore_index=True).to_csv(path, index=False)
            log(f"  {r.race_id} {name}: {sum(1 for x in rows if x['headline'])} posted headlines")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def collect_thread_comments(races: pd.DataFrame, posted: pd.DataFrame, threads_per_candidate: int = 2,
                            per_thread: int = 100, path: Path = REDDIT_CSV, budget: float = 40,
                            log=print) -> pd.DataFrame:
    """Top-level comments under each candidate's most-discussed r/politics threads.

    A top-level comment under an article about a candidate is a reaction to that
    article, so it is attributed to the candidate named in the headline. This is
    much faster than full-text comment search, which the archive often times out on.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    finished = set(zip(done["race_id"], done["candidate"])) if len(done) else set()
    posted = posted.dropna(subset=["headline"])
    frames = [done] if len(done) else []
    for _, r in races.iterrows():
        for side, name in (("D", r.dem), ("R", r.rep)):
            if (r.race_id, name) in finished:
                continue
            mine = posted[(posted["race_id"] == r.race_id) & (posted["searched_for"] == name)]
            mine = mine.sort_values("num_comments", ascending=False).head(threads_per_candidate)
            rows, failed = [], False
            for _, t in mine.iterrows():
                try:
                    got = arctic_comments(link_id=t.post_id, limit=per_thread, ttl=None, budget=budget)
                except FetchError:
                    failed = True
                    continue
                for c in got:
                    text = clean_text(c.get("body"))
                    if str(c.get("parent_id") or "").startswith("t3_") and len(text.split()) >= 4 \
                            and (c.get("author") or "").lower() != "automoderator":
                        rows.append({"race_id": r.race_id, "candidate": name, "side": side,
                                     "subreddit": "politics", "id": c.get("id"), "score": c.get("score"),
                                     "created_utc": c.get("created_utc"), "text": text})
            if failed and not rows:
                log(f"  {r.race_id} {name}: archive timed out; will retry on the next run")
                continue
            rows = rows or [{"race_id": r.race_id, "candidate": name, "side": side, "subreddit": None,
                             "id": None, "score": None, "created_utc": None, "text": None}]
            frames.append(pd.DataFrame(rows))
            pd.concat(frames, ignore_index=True).to_csv(path, index=False)
            log(f"  {r.race_id} {name}: {sum(1 for x in rows if x['text'])} thread comments")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_news() -> pd.DataFrame:
    """All collected headlines, from GDELT and from r/politics submissions, de-duplicated."""
    cols = ["race_id", "outlet", "domain", "date", "headline", "url", "via"]
    frames = []
    if NEWS_CSV.exists():
        frames.append(pd.read_csv(NEWS_CSV).assign(via="gdelt"))
    if POSTED_CSV.exists():
        frames.append(pd.read_csv(POSTED_CSV).assign(via="r/politics"))
    if not frames:
        return pd.DataFrame(columns=cols)
    news = pd.concat(frames, ignore_index=True)[cols].dropna(subset=["headline"])
    news["outlet"] = [OUTLET_NAMES.get(d, o) for d, o in zip(news["domain"], news["outlet"])]
    return news.drop_duplicates(subset=["race_id", "headline"]).reset_index(drop=True)
