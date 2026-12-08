"""SentiBot: a general emotion and sentiment reader for public discourse.

Type any word or sentence; SentiBot collects public posts that mention it
(Reddit, Bluesky, Hacker News, news headlines, X), labels each post with a
local emotion model, and reports the distribution: mean, median, mode and
outliers. The election, framing and market modules apply the same pipeline to
the 2026 U.S. midterms.
"""

__version__ = "1.0.0"
