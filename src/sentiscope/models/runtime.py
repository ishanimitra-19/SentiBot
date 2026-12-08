"""Shared plumbing for the local Hugging Face models: loading, batching, caching."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np

from ..config import CACHE_DIR

_lock = threading.Lock()


@lru_cache(maxsize=4)
def load(model_name: str):
    """Load (tokenizer, model) once per process."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    torch.set_grad_enabled(False)
    return tok, model


def run_logits(model_name: str, texts: Sequence[str], pairs: Sequence[str] | None = None,
               *, max_length: int = 128, batch_size: int = 32,
               progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Logits for each text (or text/hypothesis pair). Batches are length-sorted for speed."""
    import torch

    tok, model = load(model_name)
    n = len(texts)
    order = sorted(range(n), key=lambda i: len(texts[i]) + (len(pairs[i]) if pairs else 0))
    out: np.ndarray | None = None
    done = 0
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        a = [texts[i] for i in idx]
        b = [pairs[i] for i in idx] if pairs else None
        enc = tok(a, b, truncation="only_first" if pairs else True, max_length=max_length,
                  padding=True, return_tensors="pt")
        with torch.inference_mode():
            logits = model(**enc).logits.float().numpy()
        if out is None:
            out = np.zeros((n, logits.shape[1]), dtype=np.float32)
        out[idx] = logits
        done += len(idx)
        if progress:
            progress(done, n)
    return out if out is not None else np.zeros((0, 0), dtype=np.float32)


class PredictionCache:
    """SQLite cache of model outputs keyed by (namespace, text), so re-runs are free."""

    def __init__(self, namespace: str):
        self.namespace = namespace
        self.path = CACHE_DIR / "predictions.sqlite"
        with _lock, sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS pred (ns TEXT, key TEXT, value TEXT, PRIMARY KEY (ns, key))")

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()

    def get_many(self, texts: Sequence[str]) -> dict[int, np.ndarray]:
        found: dict[int, np.ndarray] = {}
        keys = [self._key(t) for t in texts]
        with _lock, sqlite3.connect(self.path) as db:
            for start in range(0, len(keys), 500):
                chunk = keys[start:start + 500]
                marks = ",".join("?" * len(chunk))
                rows = dict(db.execute(
                    f"SELECT key, value FROM pred WHERE ns=? AND key IN ({marks})",
                    [self.namespace, *chunk]).fetchall())
                for i, k in enumerate(chunk, start):
                    if k in rows:
                        found[i] = np.asarray(json.loads(rows[k]), dtype=np.float32)
        return found

    def put_many(self, texts: Sequence[str], values: np.ndarray) -> None:
        rows = [(self.namespace, self._key(t), json.dumps([round(float(x), 5) for x in v]))
                for t, v in zip(texts, values)]
        with _lock, sqlite3.connect(self.path) as db:
            db.executemany("INSERT OR REPLACE INTO pred VALUES (?, ?, ?)", rows)


def cached_predict(namespace: str, texts: Sequence[str],
                   compute: Callable[[list[str]], np.ndarray], width: int) -> np.ndarray:
    """Return compute(texts), reusing cached rows and computing only the misses."""
    if not len(texts):
        return np.zeros((0, width), dtype=np.float32)
    cache = PredictionCache(namespace)
    found = cache.get_many(texts)
    out = np.zeros((len(texts), width), dtype=np.float32)
    for i, v in found.items():
        out[i] = v
    missing = [i for i in range(len(texts)) if i not in found]
    if missing:
        # Compute each distinct text once.
        unique = list(dict.fromkeys(texts[i] for i in missing))
        values = compute(unique)
        lookup = dict(zip(unique, values))
        cache.put_many(unique, values)
        for i in missing:
            out[i] = lookup[texts[i]]
    return out
