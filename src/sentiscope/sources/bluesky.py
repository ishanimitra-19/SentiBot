"""Bluesky public post search (AT Protocol AppView, no login)."""
from __future__ import annotations

from datetime import datetime

from ..http import get_json
from ..schema import Post
from ..textproc import search_string
from .base import Source

ENDPOINT = "https://api.bsky.app/xrpc/app.bsky.feed.searchPosts"


def _iso(day: str | None) -> str | None:
    if not day:
        return None
    return day if "T" in day else f"{day}T00:00:00Z"


class BlueskySource(Source):
    name = "bluesky"
    label = "Bluesky"

    def __init__(self, sort: str = "latest"):
        self.sort = sort

    def search(self, query, limit=100, since=None, until=None) -> list[Post]:
        posts: list[Post] = []
        cursor = None
        while len(posts) < limit:
            params = {"q": search_string(query), "limit": min(100, limit - len(posts)),
                      "sort": self.sort, "lang": "en"}
            if since:
                params["since"] = _iso(since)
            if until:
                params["until"] = _iso(until)
            if cursor:
                params["cursor"] = cursor
            data = get_json(ENDPOINT, params)
            batch = data.get("posts") or []
            for item in batch:
                record = item.get("record") or {}
                handle = (item.get("author") or {}).get("handle")
                rkey = (item.get("uri") or "").rsplit("/", 1)[-1]
                created = record.get("createdAt")
                try:
                    created_at = datetime.fromisoformat(created.replace("Z", "+00:00")) if created else None
                except ValueError:
                    created_at = None
                posts.append(Post(
                    id=f"bluesky:{item.get('uri')}", source="bluesky", kind="post",
                    text=record.get("text") or "", created_at=created_at, author=handle,
                    url=f"https://bsky.app/profile/{handle}/post/{rkey}" if handle else None,
                    score=item.get("likeCount"), community="bsky.app",
                    meta={"reposts": item.get("repostCount"), "replies": item.get("replyCount")},
                ))
            cursor = data.get("cursor")
            if not batch or not cursor:
                break
        return posts
