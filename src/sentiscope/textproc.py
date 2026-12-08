"""Cleaning, language and relevance filters, and de-duplication."""
from __future__ import annotations

import hashlib
import html
import re
from typing import Iterable

from .schema import Post

STOPWORDS = set(
    """a about above after again against all am an and any are as at be because been before being
    below between both but by can did do does doing down during each few for from further had has
    have having he her here hers him his how i if in into is it its just me more most my no nor not
    of off on once only or other our out over own same she should so some such than that the their
    them then there these they this those through to too under until up very was we were what when
    where which while who whom why will with would you your feel feels think people most everyone
    opinion opinions sentiment general""".split()
)
_COMMON_EN = set("the be to of and a in that have i it for not on with he as you do at this but his by from".split())

_URL = re.compile(r"https?://\S+|www\.\S+")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
_TAG = re.compile(r"<[^>]+>")
_QUOTE = re.compile(r"^&gt;.*$|^>.*$", re.MULTILINE)
_WS = re.compile(r"\s+")
_WORD = re.compile(r"[A-Za-z0-9$#@'’\-]+")


def clean_text(text: str | None) -> str:
    """Strip markup, quoted replies and links; keep the author's own words."""
    if not text:
        return ""
    text = html.unescape(text)
    text = text.replace("<p>", "\n").replace("<br>", "\n")
    text = _TAG.sub(" ", text)
    text = _QUOTE.sub(" ", text)          # drop quoted parent comments
    text = _MD_LINK.sub(r"\1", text)
    text = _URL.sub(" ", text)
    text = text.replace("&amp;", "&").replace("​", "")
    return _WS.sub(" ", text).strip()


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def query_terms(query: str) -> list[str]:
    """Content words of a query. 'How do people feel about AI?' -> ['ai']."""
    toks = [w.strip("'’-") for w in words(query)]
    terms = [t for t in toks if t and t not in STOPWORDS]
    return terms or toks


def search_string(query: str, max_terms: int = 4) -> str:
    """What we send to a search API: the query itself if short, else its key terms."""
    raw = _WS.sub(" ", query.strip())
    if len(raw.split()) <= 3:
        return raw
    terms = query_terms(raw)
    # Keep the most distinctive terms (longest), in their original order.
    keep = set(sorted(terms, key=len, reverse=True)[:max_terms])
    return " ".join(t for t in terms if t in keep)


def _term_pattern(term: str) -> re.Pattern:
    # Whole-word match that still accepts plurals and possessives: "ai" matches
    # "AI" and "AI's" but not "air"; "mamdani" matches "Mamdani's".
    return re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?:'s|’s|s|es)?(?![a-z0-9])")


def is_relevant(text: str, query: str) -> bool:
    """True if the text mentions the query: every term for short queries, most for sentences."""
    terms = query_terms(query)
    if not terms:
        return True
    low = text.lower()
    hits = sum(1 for t in terms if _term_pattern(t).search(low))
    need = len(terms) if len(terms) <= 2 else max(2, round(0.6 * len(terms)))
    return hits >= need


def looks_english(text: str) -> bool:
    """Cheap language check: mostly ASCII and, for longer texts, some English function words."""
    toks = words(text)
    ascii_ratio = sum(ch.isascii() for ch in text) / max(1, len(text))
    if ascii_ratio < 0.9:
        return False
    if len(toks) < 10:
        return True
    function_words = sum(t in STOPWORDS or t in _COMMON_EN for t in toks) / len(toks)
    return function_words > 0.12


def fingerprint(text: str) -> str:
    norm = re.sub(r"[^a-z0-9 ]", "", text.lower())
    norm = _WS.sub(" ", norm).strip()[:160]
    return hashlib.sha1(norm.encode()).hexdigest()


_BOTS = {"automoderator", "[deleted]", "visualmod", "remindmebot", "sneakpeekbot"}
_DEAD = {"[removed]", "[deleted]", ""}


def preprocess(
    posts: Iterable[Post],
    query: str | None = None,
    *,
    min_words: int = 3,
    english_only: bool = True,
) -> tuple[list[Post], dict[str, int]]:
    """Clean, filter and de-duplicate. Returns kept posts and a count of what was dropped.

    A post passes the relevance filter if its own text mentions the query, or if
    it sits in a thread whose title does (`meta['thread_match']`): a reply in a
    thread about the topic is about the topic even when it never repeats the word.
    """
    kept: list[Post] = []
    seen: set[str] = set()
    dropped = {"empty_or_removed": 0, "bot": 0, "too_short": 0, "not_english": 0,
               "off_topic": 0, "duplicate": 0}
    for p in posts:
        text = clean_text(p.text)
        if text.lower() in _DEAD:
            dropped["empty_or_removed"] += 1
            continue
        if (p.author or "").lower() in _BOTS:
            dropped["bot"] += 1
            continue
        if len(words(text)) < min_words:
            dropped["too_short"] += 1
            continue
        if english_only and not looks_english(text):
            dropped["not_english"] += 1
            continue
        if query and not p.meta.get("thread_match"):
            context = text if not p.title else f"{p.title} {text}"
            if not is_relevant(context, query):
                dropped["off_topic"] += 1
                continue
        fp = fingerprint(text)
        if fp in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(fp)
        p.text = text
        kept.append(p)
    return kept, dropped
