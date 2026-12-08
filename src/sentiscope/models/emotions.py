"""The GoEmotions taxonomy (Demszky et al., 2020) and its published groupings.

27 emotions plus neutral. The sentiment grouping (positive / negative /
ambiguous) and the Ekman grouping are the ones released with the dataset.
"""
from __future__ import annotations

POSITIVE = ["admiration", "amusement", "approval", "caring", "desire", "excitement",
            "gratitude", "joy", "love", "optimism", "pride", "relief"]
NEGATIVE = ["anger", "annoyance", "disappointment", "disapproval", "disgust",
            "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness"]
AMBIGUOUS = ["confusion", "curiosity", "realization", "surprise"]
NEUTRAL = "neutral"

EMOTIONS = sorted(POSITIVE + NEGATIVE + AMBIGUOUS)
LABELS = EMOTIONS + [NEUTRAL]

EKMAN = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism",
            "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
}
EKMAN_OF = {emo: family for family, members in EKMAN.items() for emo in members}
EKMAN_OF[NEUTRAL] = NEUTRAL


def polarity_of(label: str) -> int:
    """+1 positive, -1 negative, 0 ambiguous or neutral."""
    if label in POSITIVE:
        return 1
    if label in NEGATIVE:
        return -1
    return 0


def band(valence: float) -> str:
    """Name the valence band a score falls in."""
    if valence < -0.6:
        return "very negative"
    if valence < -0.2:
        return "negative"
    if valence <= 0.2:
        return "neutral / mixed"
    if valence <= 0.6:
        return "positive"
    return "very positive"


BANDS = ["very negative", "negative", "neutral / mixed", "positive", "very positive"]
