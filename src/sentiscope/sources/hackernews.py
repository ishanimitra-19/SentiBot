"""Hacker News stories and comments, via the public Algolia search API."""
from __future__ import annotations

from ..http import get_json
from ..schema import Post, from_epoch, to_epoch
from ..textproc import search_string
from .base import Source

ENDPOINT = "https://hn.algolia.com/api/v1/search_by_date"


class HackerNewsSource(Source):
    name = "hackernews"
    label = "Hacker News"

    def search(self, query, limit=100, since=None, until=None) -> list[Post]:
        posts: list[Post] = []
        filters = []
        if since:
            filters.append(f"created_at_i>{to_epoch(since)}")
        if until:
            filters.append(f"created_at_i<{to_epoch(until)}")
        page = 0
        while len(posts) < limit and page < 5:
            params = {"query": search_string(query), "tags": "(story,comment)",
                      "hitsPerPage": min(100, limit - len(posts)), "page": page}
            if filters:
                params["numericFilters"] = ",".join(filters)
            data = get_json(ENDPOINT, params)
            hits = data.get("hits") or []
            for h in hits:
                is_comment = "comment" in (h.get("_tags") or [])
                title = h.get("story_title") or h.get("title")
                if is_comment:
                    text = h.get("comment_text") or ""
                else:
                    text = f"{h.get('title') or ''}. {h.get('story_text') or ''}".strip(". ")
                posts.append(Post(
                    id=f"hn:{h.get('objectID')}", source="hackernews",
                    kind="comment" if is_comment else "post", text=text,
                    created_at=from_epoch(h.get("created_at_i")), author=h.get("author"),
                    url=f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                    score=h.get("points"), community="news.ycombinator.com", title=title,
                ))
            if not hits or page + 1 >= (data.get("nbPages") or 1):
                break
            page += 1
        return posts
