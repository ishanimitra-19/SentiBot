from sentiscope.schema import Post
from sentiscope.textproc import clean_text, is_relevant, preprocess, query_terms, search_string


def test_clean_text_strips_links_quotes_and_markup():
    raw = "&gt; quoted parent\nI [really](http://x.y) like this https://example.com <b>a lot</b>"
    assert clean_text(raw) == "I really like this a lot"


def test_query_terms_drop_filler_words():
    assert query_terms("How do people feel about AI?") == ["ai"]
    assert search_string("what does everyone think about the new tax on electric cars") == "new tax electric cars"


def test_relevance_is_whole_word():
    assert is_relevant("AI is overhyped", "AI")
    assert is_relevant("Mamdani's plan is bold", "mamdani")
    assert not is_relevant("the air is fine and the aim is good", "AI")


def test_preprocess_filters_and_deduplicates():
    posts = [
        Post("1", "reddit", "Mamdani is doing great work in the city"),
        Post("2", "reddit", "Mamdani is doing great work in the city!!"),      # near-duplicate
        Post("3", "reddit", "[removed]"),
        Post("4", "reddit", "totally unrelated comment about cooking pasta tonight"),
        Post("5", "reddit", "he is right about that one though", meta={"thread_match": True}),
        Post("6", "reddit", "Mamdani good", author="AutoModerator"),
    ]
    kept, dropped = preprocess(posts, "mamdani")
    assert [p.id for p in kept] == ["1", "5"]
    assert dropped["duplicate"] == 1 and dropped["off_topic"] == 1 and dropped["bot"] == 1
