"""Local emotion classifier: RoBERTa-base fine-tuned on GoEmotions.

For each text the model gives an independent probability for each of 28 labels
(27 emotions + neutral). From those we derive:

* dominant label   - the single most probable label (may be 'neutral');
* top emotion      - the most probable of the 27 emotions, ignoring neutral;
* intensity        - probability of that top emotion;
* valence in [-1, 1] - share of probability mass on positive emotions minus the
  share on negative ones, after normalising the 28 probabilities to sum to 1.
  Ambiguous emotions (surprise, curiosity, confusion, realization) and neutral
  pull the score toward 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from ..config import EMOTION_MODEL
from . import emotions as E
from .runtime import cached_predict, load, run_logits


@dataclass
class EmotionOutput:
    labels: list[str]            # column names of `probs`
    probs: np.ndarray            # [n, 28] independent probabilities
    dominant: list[str]
    top_emotion: list[str]
    intensity: np.ndarray
    valence: np.ndarray


def valence_from_probs(probs: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    labels = list(labels)
    pos = [labels.index(l) for l in E.POSITIVE]
    neg = [labels.index(l) for l in E.NEGATIVE]
    total = probs.sum(axis=1)
    total[total == 0] = 1.0
    return (probs[:, pos].sum(axis=1) - probs[:, neg].sum(axis=1)) / total


class EmotionModel:
    def __init__(self, model_name: str = EMOTION_MODEL, max_length: int = 128):
        self.model_name = model_name
        self.max_length = max_length
        self._labels: list[str] | None = None

    @property
    def labels(self) -> list[str]:
        if self._labels is None:
            _, model = load(self.model_name)
            self._labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        return self._labels

    def predict_proba(self, texts: Sequence[str],
                      progress: Callable[[int, int], None] | None = None) -> np.ndarray:
        def compute(batch: list[str]) -> np.ndarray:
            logits = run_logits(self.model_name, batch, max_length=self.max_length, progress=progress)
            return 1.0 / (1.0 + np.exp(-logits))  # multi-label head: sigmoid per label

        return cached_predict(f"emotion:{self.model_name}:{self.max_length}", list(texts),
                              compute, len(self.labels))

    def predict(self, texts: Sequence[str],
                progress: Callable[[int, int], None] | None = None) -> EmotionOutput:
        labels = self.labels
        probs = self.predict_proba(texts, progress)
        if not len(texts):
            return EmotionOutput(labels, probs, [], [], np.zeros(0), np.zeros(0))
        neutral = labels.index(E.NEUTRAL)
        emo_cols = [i for i in range(len(labels)) if i != neutral]
        emo_probs = probs[:, emo_cols]
        top_idx = emo_probs.argmax(axis=1)
        return EmotionOutput(
            labels=labels,
            probs=probs,
            dominant=[labels[i] for i in probs.argmax(axis=1)],
            top_emotion=[labels[emo_cols[i]] for i in top_idx],
            intensity=emo_probs.max(axis=1),
            valence=valence_from_probs(probs, labels),
        )
