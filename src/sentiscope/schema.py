"""The one record type every source produces."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class Post:
    id: str
    source: str                 # reddit | bluesky | hackernews | news | x
    text: str
    kind: str = "post"          # post | comment | headline
    created_at: datetime | None = None
    author: str | None = None
    url: str | None = None
    score: int | None = None    # upvotes / likes, when the source reports them
    community: str | None = None  # subreddit, news domain, ...
    title: str | None = None    # thread or article title, for context
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["created_at"] = self.created_at.isoformat() if self.created_at else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Post":
        d = dict(d)
        if d.get("created_at"):
            d["created_at"] = datetime.fromisoformat(d["created_at"])
        return cls(**d)


def from_epoch(ts: float | int | str | None) -> datetime | None:
    if ts in (None, ""):
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc)


def to_epoch(value: str | datetime | int | float | None) -> int | None:
    """Accept 'YYYY-MM-DD', ISO strings or datetimes; return UTC epoch seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return int(value.timestamp())
