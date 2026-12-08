"""Registry of sources the reader can pull from."""
from __future__ import annotations

from .base import Source, SourceUnavailable
from .bluesky import BlueskySource
from .gdelt import GdeltSource
from .hackernews import HackerNewsSource
from .reddit import RedditSource
from .x import XSource

SOURCES: dict[str, type[Source]] = {
    "reddit": RedditSource,
    "bluesky": BlueskySource,
    "hackernews": HackerNewsSource,
    "news": GdeltSource,
    "x": XSource,
}
DEFAULT_SOURCES = ["reddit", "bluesky", "hackernews", "news"]


def get_source(name: str) -> Source:
    if name not in SOURCES:
        raise KeyError(f"Unknown source {name!r}; choose from {sorted(SOURCES)}")
    return SOURCES[name]()


__all__ = ["SOURCES", "DEFAULT_SOURCES", "Source", "SourceUnavailable", "get_source"]
