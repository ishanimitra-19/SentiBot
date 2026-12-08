"""Zero-shot classification by natural-language inference (local DeBERTa-v3 model).

Each candidate label is written as a hypothesis ("The author of this text
supports X."). The NLI model scores how strongly the text entails it. Stance
and targeted sentiment score two opposed hypotheses independently and leave a
text neutral unless one side clearly leads; frames take a softmax over the 15
frame hypotheses. This replaces the hosted LLM in the original plan with an
open model that runs offline.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ..config import ZEROSHOT_MODEL, ZEROSHOT_MODEL_FAST
from .runtime import cached_predict, load, run_logits

# The 15 frames of the Media Frames Corpus (Card et al., 2015), with the short
# glosses we use as hypotheses.
FRAMES = {
    "Economic": "the economy, money, jobs, costs or fundraising",
    "Capacity and resources": "the availability of resources or the capacity of systems",
    "Morality": "morality, ethics, religion or social responsibility",
    "Fairness and equality": "fairness, equality, discrimination or rights between groups",
    "Legality, constitutionality and jurisprudence": "courts, lawsuits, legality or the constitution",
    "Policy prescription and evaluation": "a specific policy proposal and whether it works",
    "Crime and punishment": "crime, law enforcement, violence or punishment",
    "Security and defense": "national security, the military or threats to safety",
    "Health and safety": "health care, public health or safety",
    "Quality of life": "everyday quality of life, community or personal well-being",
    "Cultural identity": "culture, identity, traditions or values of a group",
    "Public opinion": "polls, public opinion or voter attitudes",
    "Political": "political strategy, campaigns, endorsements or the horse race",
    "External regulation and reputation": "foreign relations or the country's international reputation",
    "Other": "something unrelated to politics or public policy",
}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class ZeroShot:
    def __init__(self, fast: bool = False, max_length: int = 160):
        self.model_name = ZEROSHOT_MODEL_FAST if fast else ZEROSHOT_MODEL
        self.max_length = max_length

    def _entailment_index(self) -> int:
        _, model = load(self.model_name)
        for i, label in model.config.id2label.items():
            if label.lower() == "entailment":
                return int(i)
        return 0

    def entailment_logits(self, texts: Sequence[str], hypotheses: Sequence[str],
                          progress: Callable[[int, int], None] | None = None) -> np.ndarray:
        """[n_texts, n_hypotheses] entailment-minus-rest logits."""
        ent = self._entailment_index()
        texts = list(texts)
        out = np.zeros((len(texts), len(hypotheses)), dtype=np.float32)
        for j, hyp in enumerate(hypotheses):
            def compute(batch: list[str], hyp=hyp) -> np.ndarray:
                logits = run_logits(self.model_name, batch, [hyp] * len(batch),
                                    max_length=self.max_length, batch_size=24)
                rest = np.delete(logits, ent, axis=1).max(axis=1)
                return (logits[:, ent] - rest)[:, None]

            out[:, j] = cached_predict(f"nli:{self.model_name}:{hyp}", texts, compute, 1)[:, 0]
            if progress:
                progress(j + 1, len(hypotheses))
        return out

    def classify(self, texts: Sequence[str], hypotheses: dict[str, str],
                 progress=None) -> tuple[list[str], np.ndarray]:
        """Pick one label per text. `hypotheses` maps label -> hypothesis sentence."""
        names = list(hypotheses)
        if not len(texts):
            return [], np.zeros((0, len(names)), dtype=np.float32)
        probs = _softmax(self.entailment_logits(texts, [hypotheses[n] for n in names], progress))
        return [names[i] for i in probs.argmax(axis=1)], probs

    # ---- task-specific helpers -------------------------------------------------

    def polar(self, texts: Sequence[str], positive: str, negative: str, *,
              names: tuple[str, str, str], threshold: float = 0.2,
              progress=None) -> tuple[list[str], np.ndarray]:
        """Score two opposed hypotheses independently.

        score = P(text entails `positive`) - P(text entails `negative`), in [-1, 1].
        A text gets the middle label unless one side leads by at least `threshold`,
        so plain reporting ("X and Y meet in debate Tuesday") stays neutral instead
        of being forced onto a side.
        """
        if not len(texts):
            return [], np.zeros(0, dtype=np.float32)
        logits = self.entailment_logits(texts, [positive, negative], progress)
        p = 1.0 / (1.0 + np.exp(-logits))
        score = p[:, 0] - p[:, 1]
        pos_name, neg_name, mid_name = names
        labels = [pos_name if v >= threshold else neg_name if v <= -threshold else mid_name
                  for v in score]
        return labels, score

    def stance(self, texts: Sequence[str], target: str, progress=None) -> tuple[list[str], np.ndarray]:
        """Author's stance toward `target`: favor / against / neither."""
        return self.polar(
            texts,
            f"The author of this text supports or approves of {target}.",
            f"The author of this text opposes or criticizes {target}.",
            names=("favor", "against", "neither"), progress=progress)

    def targeted_sentiment(self, texts: Sequence[str], target: str,
                           progress=None) -> tuple[list[str], np.ndarray]:
        """Is the text good or bad news for `target`? positive / negative / neutral."""
        return self.polar(
            texts,
            f"This is good news for {target} or portrays {target} favorably.",
            f"This is bad news for {target} or portrays {target} unfavorably.",
            names=("positive", "negative", "neutral"), progress=progress)

    def frames(self, texts: Sequence[str], progress=None) -> tuple[list[str], list[str], np.ndarray]:
        """Primary and secondary Media Frames label for each text."""
        hyps = {name: f"This text is about {gloss}." for name, gloss in FRAMES.items()}
        names = list(hyps)
        _, probs = self.classify(texts, hyps, progress)
        order = np.argsort(-probs, axis=1)
        primary = [names[i] for i in order[:, 0]]
        secondary = [names[i] for i in order[:, 1]]
        return primary, secondary, probs
