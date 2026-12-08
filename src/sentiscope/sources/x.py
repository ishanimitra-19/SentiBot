"""X (Twitter) search through the official X API v2.

X bills per post returned (pay-per-usage), so this source is strict about how
many posts it requests and reports the estimated cost before and after a call.

Setup: put either `X_BEARER_TOKEN=...`, or the pair `X_API_KEY=...` and
`X_API_SECRET=...`, in the project's `.env` file. With a key and secret the
app-only bearer token is requested from X at run time and kept in memory only.
Credentials are sent only to api.x.com and are never cached, logged or printed.

Environment:
  X_BEARER_TOKEN        or X_API_KEY + X_API_SECRET (one of the two is required)
  X_MAX_COST_PER_SEARCH most to spend on one search, in USD (default 0.10)
  X_MAX_POSTS           hard cap on posts per query (default 100)
  X_COST_PER_POST       price per post returned (default 0.005 USD)
  X_SEARCH_MODE         'recent' (last 7 days, default) or 'all' (full archive)
"""
from __future__ import annotations

from datetime import datetime

from ..config import env
import requests

from ..http import get_json
from ..schema import Post
from ..textproc import search_string
from .base import Source, SourceUnavailable

HOST = "https://api.x.com/2/tweets/search"


_token_memo: dict[str, str] = {}


def bearer_token() -> str | None:
    """Bearer token from .env, or one exchanged for the API key + secret (in memory only)."""
    token = env("X_BEARER_TOKEN")
    if token:
        return token
    key, secret = env("X_API_KEY"), env("X_API_SECRET")
    if not (key and secret):
        return None
    if key not in _token_memo:
        resp = requests.post("https://api.x.com/oauth2/token", auth=(key, secret),
                             data={"grant_type": "client_credentials"}, timeout=30)
        if resp.status_code != 200:
            raise SourceUnavailable(
                f"X rejected the API key and secret (HTTP {resp.status_code}). "
                "Check the two values in .env, or regenerate them in the X developer console.")
        _token_memo[key] = resp.json()["access_token"]
    return _token_memo[key]


def _iso(day: str | None) -> str | None:
    if not day:
        return None
    return day if "T" in day else f"{day}T00:00:00Z"


class XSource(Source):
    name = "x"
    label = "X (Twitter)"
    needs_key = True

    def __init__(self):
        self.last_cost_usd = 0.0

    @property
    def cost_per_post(self) -> float:
        return float(env("X_COST_PER_POST", "0.005"))

    @property
    def max_cost(self) -> float:
        """Most to spend on one search, in dollars."""
        return float(env("X_MAX_COST_PER_SEARCH", "0.10"))

    @property
    def max_posts(self) -> int:
        """Posts one search may return: whichever of the two limits is stricter."""
        by_cost = int(self.max_cost / self.cost_per_post + 1e-9) if self.cost_per_post > 0 else 10 ** 6
        return max(0, min(int(env("X_MAX_POSTS", "100")), by_cost))

    def available(self) -> tuple[bool, str]:
        if env("X_BEARER_TOKEN") or (env("X_API_KEY") and env("X_API_SECRET")):
            return True, ""
        return False, "No X credentials in .env (see docs/X_SETUP.md)."

    def estimate_cost(self, limit: int) -> float:
        return round(min(limit, self.max_posts) * self.cost_per_post, 2)

    def search(self, query, limit=100, since=None, until=None) -> list[Post]:
        token = bearer_token()
        if not token:
            raise SourceUnavailable("No X credentials in .env (see docs/X_SETUP.md).")
        limit = min(limit, self.max_posts)
        if limit < 10:
            # X's search returns at least 10 posts per request, so a smaller budget cannot be honoured.
            raise SourceUnavailable(
                f"the spending limit (${self.max_cost:.2f} a search) is below X's minimum request of 10 posts")
        mode = env("X_SEARCH_MODE", "recent")
        url = f"{HOST}/{'all' if mode == 'all' else 'recent'}"
        posts: list[Post] = []
        next_token = None
        while len(posts) < limit:
            params = {
                "query": f"{search_string(query)} lang:en -is:retweet",
                "max_results": max(10, min(100, limit - len(posts))),
                "tweet.fields": "created_at,public_metrics,lang,author_id",
            }
            if since:
                params["start_time"] = _iso(since)
            if until:
                params["end_time"] = _iso(until)
            if next_token:
                params["next_token"] = next_token
            # Cached for a day: re-running the same query must not be billed twice.
            data = get_json(url, params, headers={"Authorization": f"Bearer {token}"},
                            ttl=86400, retries=1)
            for t in data.get("data") or []:
                metrics = t.get("public_metrics") or {}
                created = t.get("created_at")
                posts.append(Post(
                    id=f"x:{t.get('id')}", source="x", kind="post", text=t.get("text") or "",
                    created_at=datetime.fromisoformat(created.replace("Z", "+00:00")) if created else None,
                    author=t.get("author_id"), url=f"https://x.com/i/status/{t.get('id')}",
                    score=metrics.get("like_count"), community="x.com",
                    meta={"reposts": metrics.get("retweet_count"), "replies": metrics.get("reply_count")},
                ))
            next_token = (data.get("meta") or {}).get("next_token")
            if not next_token or not data.get("data"):
                break
        posts = posts[:limit]
        self.last_cost_usd = round(len(posts) * self.cost_per_post, 3)
        return posts
