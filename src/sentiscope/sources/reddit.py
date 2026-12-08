"""Reddit, through two public archives (no Reddit login needed).

* PullPush  - full-text search across all of Reddit. Lags real time by weeks.
* Arctic Shift - current data, but every search must name a subreddit or thread.

For an open query we combine them: PullPush finds mentions anywhere and shows
which subreddits talk about the topic; Arctic Shift then pulls recent threads
whose *title* matches from those subreddits, plus the comments under them.
"""
from __future__ import annotations

from collections import Counter

from ..http import FetchError, get_json
from ..schema import Post, from_epoch, to_epoch
from ..textproc import search_string
from .base import Source

ARCTIC = "https://arctic-shift.photon-reddit.com/api"
PULLPUSH = "https://api.pullpush.io/reddit/search"
DEFAULT_SUBREDDITS = ["news", "politics", "technology", "AskReddit"]


def _comment_post(c: dict, *, title: str | None = None, thread_match: bool = False) -> Post:
    link = (c.get("link_id") or "").replace("t3_", "")
    sub = c.get("subreddit")
    permalink = c.get("permalink") or (f"/r/{sub}/comments/{link}/_/{c.get('id')}/" if sub and link else None)
    return Post(
        id=f"reddit:c:{c.get('id')}", source="reddit", kind="comment", text=c.get("body") or "",
        created_at=from_epoch(c.get("created_utc")), author=c.get("author"),
        url=f"https://www.reddit.com{permalink}" if permalink else None,
        score=c.get("score"), community=f"r/{sub}" if sub else None, title=title,
        meta={"link_id": link, "thread_match": thread_match},
    )


def _submission_post(s: dict) -> Post:
    title = s.get("title") or ""
    body = s.get("selftext") or ""
    if body in ("[removed]", "[deleted]"):
        body = ""
    sub = s.get("subreddit")
    return Post(
        id=f"reddit:p:{s.get('id')}", source="reddit", kind="post",
        text=f"{title}. {body}".strip() if body else title,
        created_at=from_epoch(s.get("created_utc")), author=s.get("author"),
        url=f"https://www.reddit.com/r/{sub}/comments/{s.get('id')}/" if sub else None,
        score=s.get("score"), community=f"r/{sub}" if sub else None, title=title,
        meta={"num_comments": s.get("num_comments")},
    )


def _top_level(c: dict) -> bool:
    return str(c.get("parent_id") or "").startswith("t3_")


# ---- Arctic Shift primitives (also used by the election and market collectors) ----

def arctic_posts(subreddit: str, title: str | None = None, *, since=None, until=None,
                 limit: int = 25, ttl: float | None = 3600, budget: float | None = None) -> list[dict]:
    params = {"subreddit": subreddit, "limit": min(limit, 100), "sort": "desc",
              "fields": "id,title,selftext,score,created_utc,num_comments,subreddit,author,url"}
    if title:
        params["title"] = title
    if since:
        params["after"] = to_epoch(since)
    if until:
        params["before"] = to_epoch(until)
    return get_json(f"{ARCTIC}/posts/search", params, ttl=ttl, budget=budget).get("data") or []


def arctic_comments(*, subreddit: str | None = None, body: str | None = None,
                    link_id: str | None = None, since=None, until=None, limit: int = 100,
                    sort: str = "desc", ttl: float | None = 3600,
                    budget: float | None = None) -> list[dict]:
    params = {"limit": min(limit, 100), "sort": sort,
              "fields": "id,body,score,created_utc,author,subreddit,link_id,parent_id"}
    if subreddit:
        params["subreddit"] = subreddit
    if body:
        params["body"] = body
    if link_id:
        params["link_id"] = link_id
    if since:
        params["after"] = to_epoch(since)
    if until:
        params["before"] = to_epoch(until)
    return get_json(f"{ARCTIC}/comments/search", params, ttl=ttl, budget=budget).get("data") or []


def pullpush(kind: str, query: str, *, since=None, until=None, limit: int = 100,
             subreddit: str | None = None, budget: float | None = 25) -> list[dict]:
    params = {"q": query, "size": min(limit, 100), "sort": "desc", "sort_type": "created_utc"}
    if subreddit:
        params["subreddit"] = subreddit
    if since:
        params["after"] = to_epoch(since)
    if until:
        params["before"] = to_epoch(until)
    # One attempt only: PullPush rate-limits hard, and a refusal should be respected, not retried.
    return get_json(f"{PULLPUSH}/{kind}/", params, retries=0, budget=budget).get("data") or []


class RedditSource(Source):
    name = "reddit"
    label = "Reddit"

    def __init__(self, subreddits: list[str] | None = None, max_threads: int = 4,
                 comments_per_thread: int = 40):
        self.subreddits = subreddits
        self.max_threads = max_threads
        self.comments_per_thread = comments_per_thread
        self.notes: list[str] = []

    def search(self, query, limit=100, since=None, until=None) -> list[Post]:
        q = search_string(query)
        posts: list[Post] = []
        self.notes = []
        sub_counts: Counter = Counter()

        # 1) Reddit-wide full-text search (archive lags by some weeks).
        for kind, share in (("comment", 0.5), ("submission", 0.2)):
            try:
                rows = pullpush(kind, q, since=since, until=until, limit=max(10, int(limit * share)))
            except FetchError as exc:
                self.notes.append(f"Reddit-wide {kind} search was unavailable")
                continue
            for r in rows:
                sub_counts[r.get("subreddit")] += 1
                posts.append(_comment_post(r) if kind == "comment" else _submission_post(r))

        # 2) Fresh threads whose title matches, from the subreddits that discuss the topic.
        subs = list(self.subreddits or [])
        if not subs:
            subs = [s for s, _ in sub_counts.most_common(3) if s] + DEFAULT_SUBREDDITS
        subs = list(dict.fromkeys(subs))[:5]
        threads: list[dict] = []
        for sub in subs:
            try:
                threads += arctic_posts(sub, q, since=since, until=until, limit=10, budget=15)
            except FetchError as exc:
                self.notes.append(f"r/{sub} did not answer in time")
        posts += [_submission_post(t) for t in threads]

        # 3) Comments under the most-discussed matching threads.
        threads.sort(key=lambda t: t.get("num_comments") or 0, reverse=True)
        for t in threads[: self.max_threads]:
            if len(posts) >= limit * 1.5 or not (t.get("num_comments") or 0):
                break
            try:
                rows = arctic_comments(link_id=t["id"], limit=self.comments_per_thread, budget=15)
            except FetchError as exc:
                self.notes.append(f"a thread in r/{t.get('subreddit')} did not answer in time")
                continue
            # A top-level comment answers the post itself, so it inherits the thread's
            # topic. Deeper replies drift, so they must mention the query themselves.
            for r in rows:
                top = _top_level(r)
                posts.append(_comment_post(r, title=t.get("title") if top else None, thread_match=top))
        return posts
