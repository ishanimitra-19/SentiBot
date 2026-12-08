"""News headlines from the GDELT DOC 2.0 API (rolling window of about three months).

GDELT returns headlines and links, not article bodies, so news is analysed at
headline level. GDELT allows one request every five seconds; `http.get_json`
enforces that.
"""
from __future__ import annotations

from datetime import datetime, timezone

from ..http import FetchError, get_json
from ..schema import Post
from ..textproc import query_terms, search_string
from .base import Source, SourceUnavailable

ENDPOINT = "https://api.gdeltproject.org/api/v2/doc/doc"


def _stamp(day: str | None, end: bool = False) -> str | None:
    if not day:
        return None
    return day.replace("-", "")[:8] + ("235959" if end else "000000")


def gdelt_query(text: str, domains: list[str] | None = None) -> str:
    """Build a GDELT query: quoted phrases, English sources, optional outlet filter."""
    q = text.strip()
    if " " in q and not q.startswith(("(", '"')):
        q = f'"{q}"'
    q += " sourcelang:english"
    if domains:
        if len(domains) == 1:
            q += f" domainis:{domains[0]}"
        else:
            q += " (" + " OR ".join(f"domainis:{d}" for d in domains) + ")"
    return q


def fetch_headlines(raw_query: str, *, since=None, until=None, limit: int = 250,
                    ttl: float | None = 3600, budget: float | None = None,
                    timeout: float = 30) -> list[Post]:
    """Run an already-built GDELT query string."""
    params = {"query": raw_query, "mode": "artlist", "format": "json",
              "maxrecords": min(limit, 250), "sort": "datedesc"}
    if since:
        params["startdatetime"] = _stamp(since)
    if until:
        params["enddatetime"] = _stamp(until, end=True)
    data = get_json(ENDPOINT, params, ttl=ttl, retries=5, budget=budget, timeout=timeout)
    posts = []
    for a in data.get("articles") or []:
        seen = a.get("seendate")
        try:
            created = datetime.strptime(seen, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc) if seen else None
        except ValueError:
            created = None
        title = " ".join((a.get("title") or "").split())
        posts.append(Post(
            id=f"news:{a.get('url')}", source="news", kind="headline", text=title,
            created_at=created, url=a.get("url"), community=a.get("domain"), title=title,
            meta={"country": a.get("sourcecountry"), "language": a.get("language")},
        ))
    return posts


class GdeltSource(Source):
    name = "news"
    label = "News headlines (GDELT)"

    def __init__(self, domains: list[str] | None = None):
        self.domains = domains

    def search(self, query, limit=100, since=None, until=None) -> list[Post]:
        q = search_string(query)
        if any(len(t) < 3 for t in query_terms(q)):
            raise SourceUnavailable(
                "GDELT rejects search words shorter than three letters; "
                "try a longer form (for example 'artificial intelligence').")
        try:
            # One request returns up to 250 headlines, so always ask for the maximum.
            return fetch_headlines(gdelt_query(q, self.domains), since=since, until=until,
                                   limit=250, budget=40)
        except FetchError as exc:
            raise SourceUnavailable("GDELT did not answer in time; it rate-limits heavily, so try again in a minute.")
