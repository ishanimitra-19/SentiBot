"""Evaluate the emotion model and the VADER baseline on the GoEmotions test split.

GoEmotions (Demszky et al., 2020) is 58k Reddit comments hand-labelled with 27
emotions or neutral. The test split has 5,427 comments. Two views:

* emotion level  - does the model's top label match one of the human labels?
  macro-F1 over the 28 labels (multi-label, threshold 0.5 on each probability).
* polarity level - map human labels to positive / negative / neutral with the
  dataset's own sentiment grouping, and compare both the model's valence score
  and VADER's compound score against it. This is the like-for-like comparison
  with the lexicon baseline, which has no emotion labels.

Note: the model was fine-tuned on the GoEmotions *training* split, so this is
an in-domain test, not evidence about other platforms or topics.
"""
from __future__ import annotations

import csv
import io

import numpy as np
import requests
from sklearn.metrics import accuracy_score, f1_score

from ..config import DATA_DIR, USER_AGENT
from ..models import EmotionModel, vader_scores
from ..models import emotions as E

BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
LOCAL = DATA_DIR / "goemotions"


def _download(name: str) -> str:
    LOCAL.mkdir(parents=True, exist_ok=True)
    path = LOCAL / name
    if not path.exists():
        resp = requests.get(f"{BASE}/{name}", headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        path.write_text(resp.text)
    return path.read_text()


def load_test() -> tuple[list[str], list[list[str]]]:
    names = _download("emotions.txt").split()
    texts, labels = [], []
    for row in csv.reader(io.StringIO(_download("test.tsv")), delimiter="\t", quoting=csv.QUOTE_NONE):
        if len(row) >= 2:
            texts.append(row[0])
            labels.append([names[int(i)] for i in row[1].split(",")])
    return texts, labels


def gold_polarity(labels: list[str]) -> str | None:
    """Polarity of a human annotation; None when it mixes positive and negative."""
    pol = {E.polarity_of(l) for l in labels if l not in E.AMBIGUOUS}
    if pol == {1}:
        return "positive"
    if pol == {-1}:
        return "negative"
    if pol <= {0}:
        return "neutral"
    return None


def evaluate(limit: int | None = None, progress=None) -> dict:
    texts, gold = load_test()
    if limit:
        texts, gold = texts[:limit], gold[:limit]
    model = EmotionModel()
    out = model.predict(texts, progress)
    names = out.labels

    # ---- emotion level ------------------------------------------------------
    y_true = np.array([[int(n in g) for n in names] for g in gold])
    y_pred = (out.probs >= 0.5).astype(int)
    top1_hit = float(np.mean([d in g for d, g in zip(out.dominant, gold)]))
    per_label = f1_score(y_true, y_pred, average=None, zero_division=0)
    emotion = {
        "n": len(texts),
        "macro_f1_threshold_0.5": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 3),
        "micro_f1_threshold_0.5": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 3),
        "macro_f1_by_threshold": {str(t): round(float(f1_score(
            y_true, (out.probs >= t).astype(int), average="macro", zero_division=0)), 3)
            for t in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5)},
        "micro_f1_by_threshold": {str(t): round(float(f1_score(
            y_true, (out.probs >= t).astype(int), average="micro", zero_division=0)), 3)
            for t in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5)},
        "top1_in_gold": round(top1_hit, 3),
        "per_label_f1": {n: round(float(v), 3) for n, v in sorted(zip(names, per_label), key=lambda kv: -kv[1])},
    }

    # ---- polarity level: model valence vs VADER ----------------------------
    gold_pol = [gold_polarity(g) for g in gold]
    keep = [i for i, g in enumerate(gold_pol) if g is not None]
    truth = [gold_pol[i] for i in keep]
    model_pol = ["positive" if v > 0.2 else "negative" if v < -0.2 else "neutral" for v in out.valence[keep]]
    vader = vader_scores([texts[i] for i in keep])
    vader_pol = ["positive" if v >= 0.05 else "negative" if v <= -0.05 else "neutral" for v in vader]
    order = ["negative", "neutral", "positive"]
    polarity = {"n": len(keep), "class_counts": {c: truth.count(c) for c in order}}
    for name, pred in (("emotion_model_valence", model_pol), ("vader", vader_pol)):
        polarity[name] = {
            "accuracy": round(float(accuracy_score(truth, pred)), 3),
            "macro_f1": round(float(f1_score(truth, pred, average="macro", labels=order)), 3),
            "per_class_f1": {c: round(float(v), 3) for c, v in
                             zip(order, f1_score(truth, pred, average=None, labels=order))},
        }
    majority = max(order, key=truth.count)
    polarity["majority_class"] = {
        "label": majority, "accuracy": round(truth.count(majority) / len(truth), 3),
        "macro_f1": round(float(f1_score(truth, [majority] * len(truth), average="macro", labels=order,
                                         zero_division=0)), 3)}
    return {"emotion_level": emotion, "polarity_level": polarity, "model": model.model_name}
