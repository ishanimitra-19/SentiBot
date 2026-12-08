import pytest

from sentiscope.sources import bluesky, gdelt, hackernews, reddit, x
from sentiscope.sources.base import SourceUnavailable


def test_bluesky_parses_posts(monkeypatch):
    payload = {"posts": [{"uri": "at://did:plc:abc/app.bsky.feed.post/3kxyz", "likeCount": 7,
                          "author": {"handle": "sam.bsky.social"},
                          "record": {"text": "AI is wild", "createdAt": "2026-12-01T10:00:00.000Z"}}]}
    monkeypatch.setattr(bluesky, "get_json", lambda *a, **k: payload)
    posts = bluesky.BlueskySource().search("AI", limit=10)
    assert posts[0].text == "AI is wild" and posts[0].score == 7
    assert posts[0].url == "https://bsky.app/profile/sam.bsky.social/post/3kxyz"


def test_hackernews_parses_comments_and_stories(monkeypatch):
    payload = {"nbPages": 1, "hits": [
        {"objectID": "1", "_tags": ["comment"], "comment_text": "<p>I like it</p>", "story_title": "AI news",
         "created_at_i": 1796000000, "author": "pg"},
        {"objectID": "2", "_tags": ["story"], "title": "Show HN: AI thing", "points": 42, "created_at_i": 1796000001}]}
    monkeypatch.setattr(hackernews, "get_json", lambda *a, **k: payload)
    posts = hackernews.HackerNewsSource().search("AI", limit=10)
    assert [p.kind for p in posts] == ["comment", "post"] and posts[1].score == 42


def test_gdelt_query_and_short_word_guard(monkeypatch):
    assert gdelt.gdelt_query("zohran mamdani", ["cnn.com", "foxnews.com"]) == \
        '"zohran mamdani" sourcelang:english (domainis:cnn.com OR domainis:foxnews.com)'
    with pytest.raises(SourceUnavailable):
        gdelt.GdeltSource().search("AI")
    payload = {"articles": [{"url": "https://cnn.com/a", "title": "Mamdani  wins", "seendate": "20261201T120000Z",
                             "domain": "cnn.com"}]}
    monkeypatch.setattr(gdelt, "get_json", lambda *a, **k: payload)
    posts = gdelt.GdeltSource().search("mamdani")
    assert posts[0].text == "Mamdani wins" and posts[0].kind == "headline" and posts[0].community == "cnn.com"


def test_x_needs_credentials_and_caps_cost(monkeypatch):
    for var in ("X_BEARER_TOKEN", "X_API_KEY", "X_API_SECRET"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(x, "env", lambda name, default=None: default)
    src = x.XSource()
    assert src.available()[0] is False
    with pytest.raises(SourceUnavailable):
        src.search("AI")
    assert src.max_posts == 20                      # $0.10 a search at $0.005 a post
    assert src.estimate_cost(1000) == 0.1           # never more than the per-search budget


def test_x_parses_posts_and_reports_cost(monkeypatch):
    values = {"X_BEARER_TOKEN": "test-token", "X_MAX_POSTS": "100", "X_COST_PER_POST": "0.005"}
    monkeypatch.setattr(x, "env", lambda name, default=None: values.get(name, default))
    seen = {}
    calls = []

    def fake(url, params, headers=None, **k):
        seen.update(url=url, params=params, headers=headers)
        calls.append(params["max_results"])
        return {"data": [{"id": "9", "text": "AI is fine", "created_at": "2026-12-01T10:00:00.000Z",
                          "public_metrics": {"like_count": 3}}], "meta": {}}

    monkeypatch.setattr(x, "get_json", fake)
    src = x.XSource()
    posts = src.search("AI", limit=200)
    assert calls == [20]                            # asked X for 20 posts, not 200: the $0.10 budget
    assert posts[0].score == 3 and src.last_cost_usd == 0.005
    assert seen["url"].endswith("/2/tweets/search/recent")
    assert seen["headers"] == {"Authorization": "Bearer test-token"}
    assert "lang:en -is:retweet" in seen["params"]["query"]


def test_reddit_combines_archives(monkeypatch):
    monkeypatch.setattr(reddit, "pullpush", lambda kind, q, **k: (
        [{"id": "c1", "body": "mamdani rocks", "subreddit": "nyc", "created_utc": 1, "link_id": "t3_p1"}]
        if kind == "comment" else []))
    monkeypatch.setattr(reddit, "arctic_posts", lambda sub, q, **k: (
        [{"id": "p9", "title": "Mamdani rally", "subreddit": sub, "num_comments": 5, "created_utc": 2}]
        if sub == "nyc" else []))
    monkeypatch.setattr(reddit, "arctic_comments", lambda **k: [
        {"id": "c2", "body": "top-level take", "parent_id": "t3_p9", "link_id": "t3_p9", "subreddit": "nyc"},
        {"id": "c3", "body": "a reply that drifts", "parent_id": "t1_c2", "link_id": "t3_p9", "subreddit": "nyc"}])
    posts = reddit.RedditSource().search("mamdani", limit=50)
    by_id = {p.id: p for p in posts}
    assert {"reddit:c:c1", "reddit:p:p9", "reddit:c:c2", "reddit:c:c3"} <= set(by_id)
    assert by_id["reddit:c:c2"].meta["thread_match"] is True
    assert by_id["reddit:c:c3"].meta["thread_match"] is False


def test_reader_reports_what_it_is_doing(monkeypatch):
    from sentiscope import reader
    from sentiscope.schema import Post
    from sentiscope.sources.base import Source, SourceUnavailable

    class Fake(Source):
        def __init__(self, name, label, posts=None, error=None):
            self.name, self.label, self._posts, self._error = name, label, posts or [], error

        def search(self, query, limit=100, since=None, until=None):
            if self._error:
                raise SourceUnavailable(self._error)
            return self._posts

    fakes = {"reddit": Fake("reddit", "Reddit", [Post("1", "reddit", "AI is great"), Post("2", "reddit", "AI is bad")]),
             "bluesky": Fake("bluesky", "Bluesky", error="refused")}
    monkeypatch.setattr(reader, "get_source", lambda name: fakes[name])
    seen = []
    posts, fetched, notes = reader.collect("AI", ["reddit", "bluesky"], 10, None, None,
                                           progress=lambda msg, frac, done=False: seen.append((msg, done)))
    assert seen[0] == ("Reading Reddit posts · Scanning Bluesky…", False)        # says what is in flight
    assert ("Reddit: found 2 posts", True) in seen
    assert ("Bluesky skipped: refused", True) in seen
    assert fetched == {"reddit": 2, "bluesky": 0} and len(posts) == 2


def test_auto_plan_uses_every_usable_source(monkeypatch):
    from sentiscope import config, reader
    from sentiscope.sources import x

    monkeypatch.setattr(x, "env", lambda name, default=None: default)          # no X credentials
    plan = reader.auto_plan("mamdani")
    assert plan.sources == ["reddit", "bluesky", "hackernews", "news"]
    assert plan.limit_per_source == 200 and plan.since is None and plan.stance is False
    assert plan.x_cost_estimate == 0

    values = {"X_BEARER_TOKEN": "t", "X_MAX_POSTS": "100", "X_COST_PER_POST": "0.005"}
    monkeypatch.setattr(x, "env", lambda name, default=None: values.get(name, default))
    monkeypatch.setattr(config, "env", lambda name, default=None: default)
    plan = reader.auto_plan("mamdani")
    assert plan.sources[-1] == "x" and plan.x_cost_estimate == 0.1             # joins once keys exist
    assert "capped at 20 posts: up to $0.10" in plan.describe()

    monkeypatch.setattr(config, "env", lambda name, default=None: "off" if name == "X_AUTO" else default)
    assert "x" not in reader.auto_plan("mamdani").sources                       # and can be switched off


def test_x_budget_follows_settings_and_refuses_when_too_small(monkeypatch):
    values = {"X_BEARER_TOKEN": "t", "X_MAX_COST_PER_SEARCH": "0.25"}
    monkeypatch.setattr(x, "env", lambda name, default=None: values.get(name, default))
    assert x.XSource().max_posts == 50                                           # $0.25 / $0.005
    values["X_MAX_POSTS"] = "30"
    assert x.XSource().max_posts == 30                                           # the stricter limit wins
    values.update(X_MAX_COST_PER_SEARCH="0.01", X_MAX_POSTS="100")               # 2 posts: under X's minimum
    monkeypatch.setattr(x, "get_json", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call X")))
    with pytest.raises(SourceUnavailable):
        x.XSource().search("AI", limit=200)
