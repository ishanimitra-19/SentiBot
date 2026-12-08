"""Human annotation workflow (Section 3.2 of the progress report).

1. `sample` draws a stratified random sample of labelled items and writes a
   sheet with one blank column per annotator and task. Model labels are kept in
   a separate key file so annotators work blind.
2. Both annotators fill their columns independently.
3. `score` reports Cohen's kappa between the annotators and, against each
   annotator, the model's accuracy and macro-F1.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from ..config import DATA_DIR

ANNOTATION_DIR = DATA_DIR / "annotation"
TASKS = {
    "sentiment": ["positive", "neutral", "negative"],
    "stance": ["favor", "neither", "against"],
    "frame": None,   # any of the 15 Media Frames labels
}


def sample(items: pd.DataFrame, n: int = 100, seed: int = 13, out_dir: Path = ANNOTATION_DIR) -> Path:
    """`items` needs: text, target, and any of model_sentiment / model_stance / model_frame."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items = items.dropna(subset=["text"]).drop_duplicates("text")
    strata = "source" if "source" in items else None
    if strata:
        per = max(1, n // items[strata].nunique())
        picked = pd.concat([g.sample(min(len(g), per), random_state=seed)
                            for _, g in items.groupby(strata)])
        if len(picked) < n:
            rest = items.drop(picked.index)
            picked = pd.concat([picked, rest.sample(min(len(rest), n - len(picked)), random_state=seed)])
    else:
        picked = items.sample(min(len(items), n), random_state=seed)
    picked = picked.sample(frac=1, random_state=seed).reset_index(drop=True)
    picked.insert(0, "item_id", range(1, len(picked) + 1))
    sheet = picked[["item_id"] + [c for c in ("source", "target", "text") if c in picked]].copy()
    for task in TASKS:
        if f"model_{task}" in picked:
            sheet[f"{task}_annotator_1"] = ""
            sheet[f"{task}_annotator_2"] = ""
    sheet.to_csv(out_dir / "annotation_sheet.csv", index=False)
    picked[["item_id"] + [c for c in picked if c.startswith("model_")]].to_csv(out_dir / "model_key.csv", index=False)
    return out_dir / "annotation_sheet.csv"


def score(out_dir: Path = ANNOTATION_DIR) -> dict:
    sheet = pd.read_csv(out_dir / "annotation_sheet.csv", dtype=str).fillna("")
    key = pd.read_csv(out_dir / "model_key.csv", dtype=str).fillna("")
    df = sheet.merge(key, on="item_id")
    report = {}
    for task in TASKS:
        a, b, m = f"{task}_annotator_1", f"{task}_annotator_2", f"model_{task}"
        if a not in df:
            continue
        norm = lambda s: s.str.strip().str.lower()
        da, db, dm = norm(df[a]), norm(df[b]), norm(df[m])
        both = (da != "") & (db != "")
        if both.sum() < 10:
            report[task] = {"status": f"only {int(both.sum())} items labelled by both annotators"}
            continue
        entry = {"n": int(both.sum()),
                 "cohens_kappa_between_annotators": round(float(cohen_kappa_score(da[both], db[both])), 3)}
        for name, human in (("annotator_1", da), ("annotator_2", db)):
            entry[f"model_vs_{name}"] = {
                "accuracy": round(float(accuracy_score(human[both], dm[both])), 3),
                "macro_f1": round(float(f1_score(human[both], dm[both], average="macro", zero_division=0)), 3),
                "cohens_kappa": round(float(cohen_kappa_score(human[both], dm[both])), 3)}
        report[task] = entry
    return report
