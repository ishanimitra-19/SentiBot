"""Polite HTTP: per-host rate limiting, retries with backoff, and a disk cache.

Every source goes through `get_json`, so collection is reproducible (cached
responses are replayed) and no public API is hit faster than it allows.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any
from urllib.parse import urlparse

import requests

from .config import CACHE_DIR, USER_AGENT

HTTP_CACHE = CACHE_DIR / "http"
HTTP_CACHE.mkdir(parents=True, exist_ok=True)

# Minimum seconds between requests to a host.
MIN_INTERVAL = {
    "api.gdeltproject.org": 12.0,             # GDELT asks for one request per 5 s
    "arctic-shift.photon-reddit.com": 2.5,   # the archive answers "slow down" when pushed
    "api.pullpush.io": 1.5,
    "en.wikipedia.org": 8.0,
    "query2.finance.yahoo.com": 0.5,
}
_last_call: dict[str, float] = {}
_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT


class FetchError(RuntimeError):
    pass


def _cache_path(url: str, params: dict | None) -> Any:
    key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    return HTTP_CACHE / f"{key}.json"


def get_json(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    *,
    ttl: float | None = 3600,
    retries: int = 4,
    timeout: float = 30,
    budget: float | None = None,
) -> Any:
    """GET a JSON document. `ttl` is the cache lifetime in seconds (None = forever, 0 = off).

    `budget` caps the total seconds spent on this call, retries included, so an
    interactive query never hangs on one slow archive.

    Headers (which may carry credentials) are never part of the cache key and are
    never written to disk.
    """
    started = time.time()

    def out_of_time(extra: float = 0.0) -> bool:
        return budget is not None and time.time() - started + extra > budget

    path = _cache_path(url, params)
    if ttl != 0 and path.exists():
        if ttl is None or time.time() - path.stat().st_mtime < ttl:
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                path.unlink(missing_ok=True)

    host = urlparse(url).netloc
    wait = MIN_INTERVAL.get(host, 0.3)
    last_error = "no attempt made"
    for attempt in range(retries + 1):
        gap = time.time() - _last_call.get(host, 0.0)
        if gap < wait:
            time.sleep(wait - gap)
        if attempt and out_of_time():
            last_error += " (gave up: time budget reached)"
            break
        _last_call[host] = time.time()
        this_timeout = timeout if budget is None else max(3.0, min(timeout, budget - (time.time() - started)))
        try:
            resp = _session.get(url, params=params, headers=headers, timeout=this_timeout)
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:120]}"
            if out_of_time(2.0):
                break
            time.sleep(min(30, 2 ** attempt * 2))
            continue
        if resp.status_code == 200:
            try:
                data = resp.json()
            except ValueError:
                # GDELT answers rate-limit notices as plain text with status 200.
                last_error = f"non-JSON reply: {resp.text[:120]!r}"
                if out_of_time(3.0):
                    break
                time.sleep(min(30, 2 ** attempt * 3))
                continue
            if ttl != 0:
                path.write_text(json.dumps(data))
            return data
        last_error = f"HTTP {resp.status_code}: {resp.text[:160]!r}"
        if resp.status_code in (400, 401, 403, 404):
            break  # not worth retrying
        pause = min(45, 2 ** attempt * 3)      # 422/429/5xx: back off and retry
        if resp.status_code == 429:
            # Honour the server's own reset hint when it sends one.
            hint = resp.headers.get("retry-after") or resp.headers.get("x-ratelimit-reset")
            if hint and hint.replace(".", "", 1).isdigit():
                pause = min(65.0, float(hint) + 1.0)
        if out_of_time(pause):
            break
        time.sleep(pause)
    raise FetchError(f"{host}: {last_error}")
