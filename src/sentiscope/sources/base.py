"""Source interface. A source turns a query into a list of `Post`s."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..schema import Post


class SourceUnavailable(RuntimeError):
    """Raised when a source cannot serve this query (no key, query too short, ...)."""


class Source(ABC):
    name: str = "source"
    label: str = "Source"
    needs_key: bool = False

    def available(self) -> tuple[bool, str]:
        """(usable right now?, reason if not)."""
        return True, ""

    @abstractmethod
    def search(self, query: str, limit: int = 100, since: str | None = None,
               until: str | None = None) -> list[Post]:
        ...
