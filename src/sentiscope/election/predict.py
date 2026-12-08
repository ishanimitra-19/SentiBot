"""Election experiments (Sections 3.3.1 and 3.3.3 of the progress report).

1. Winner prediction: the sign rule of the preliminary experiment (higher mean
   sentiment wins) and logistic regression, against prior-cycle partisanship.
2. Margin prediction: linear regression, scored by MAE, RMSE and Pearson r.
3. Social sentiment versus swing: correlation of the Reddit stance difference
   with the change in margin since the previous election for the seat.

All fitted models are evaluated with five-fold cross-validation at race level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _clf_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"n": int(len(y)), "accuracy": round(float(accuracy_score(y, pred)), 3),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 3),
            "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 3)}


def _reg_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    r = stats.pearsonr(y, pred)[0] if len(y) > 2 and np.std(pred) > 0 else float("nan")
    return {"n": int(len(y)), "mae": round(float(np.abs(err).mean()), 2),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 2), "pearson_r": round(float(r), 3)}


def _cv_classify(X: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    pred = np.zeros_like(y)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in folds.split(X, y):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
    return pred


def _cv_regress(X: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    pred = np.zeros_like(y, dtype=float)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(X):
        model = make_pipeline(StandardScaler(), LinearRegression())
        pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
    return pred


def correlation(x: pd.Series, y: pd.Series) -> dict:
    ok = x.notna() & y.notna()
    if ok.sum() < 4 or x[ok].std() == 0:
        return {"n": int(ok.sum())}
    r, p = stats.pearsonr(x[ok], y[ok])
    rho, p_s = stats.spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "pearson_r": round(float(r), 3), "p_value": round(float(p), 4),
            "spearman_rho": round(float(rho), 3), "spearman_p": round(float(p_s), 4)}


def run_election_experiments(features: pd.DataFrame, min_mentions: int = 5) -> dict:
    """`features` is the race table from `race_features`."""
    out: dict = {"n_races_total": int(len(features))}
    f = features.copy()
    f["y"] = (f["winner"] == "D").astype(int)
    out["class_balance"] = {"D": int(f["y"].sum()), "R": int((1 - f["y"]).sum())}

    def subset(prefix: str) -> pd.DataFrame:
        """Races where both candidates were mentioned and there is enough text overall."""
        col = f"{prefix}_n"
        if col not in f:
            return f.iloc[0:0]
        return f[(f[col] >= min_mentions) & (f[f"{prefix}_n_D"] > 0) & (f[f"{prefix}_n_R"] > 0)]

    # ---- 1. sign rule: the candidate with the higher mean sentiment wins --------
    rule = {}
    for name, prefix in (("news_targeted_sentiment", "news"), ("news_vader_baseline", "newsv"),
                         ("reddit_stance", "reddit"), ("reddit_vader_baseline", "redditv")):
        s = subset(prefix)
        if len(s) < 5:
            rule[name] = {"n": int(len(s))}
            continue
        diff = s[f"{prefix}_diff"].to_numpy()
        pred = (diff > 0).astype(int)
        y_sub = s["y"].to_numpy()
        m = _clf_metrics(y_sub, pred)
        m["ties_predicted_R"] = int((diff == 0).sum())
        m["margin_correlation"] = correlation(s[f"{prefix}_diff"], s["margin"])
        # Baselines on exactly these races, so the comparison is like for like.
        m["same_races"] = {"class_balance": {"D": int(y_sub.sum()), "R": int((1 - y_sub).sum())},
                           "always_D": _clf_metrics(y_sub, np.ones_like(y_sub))}
        sp = s.dropna(subset=["prior_margin"])
        if len(sp):
            m["same_races"]["prior_cycle_winner"] = _clf_metrics(
                sp["y"].to_numpy(), (sp["prior_margin"] > 0).astype(int).to_numpy())
        rule[name] = m
    y_all = f["y"].to_numpy()
    rule["always_D"] = _clf_metrics(y_all, np.ones_like(y_all))
    rule["always_R"] = _clf_metrics(y_all, np.zeros_like(y_all))
    base = f.dropna(subset=["prior_margin"])
    rule["prior_cycle_winner"] = _clf_metrics(base["y"].to_numpy(), (base["prior_margin"] > 0).astype(int).to_numpy())
    out["sign_rule"] = rule

    # ---- 2. cross-validated models vs the partisanship baseline -----------------
    feature_sets = {
        "baseline_prior_margin": ["prior_margin"],
        "news_only": ["newsc_diff", "news_log_ratio"],
        "reddit_only": ["redditc_diff", "reddit_log_ratio"],
        "news_plus_prior": ["prior_margin", "newsc_diff", "news_log_ratio"],
        "reddit_plus_prior": ["prior_margin", "redditc_diff", "reddit_log_ratio"],
        "all_text_plus_prior": ["prior_margin", "newsc_diff", "news_log_ratio", "redditc_diff", "reddit_log_ratio"],
    }
    models = {}
    for name, cols in feature_sets.items():
        if any(c not in f for c in cols):
            continue
        d = f.dropna(subset=cols + ["margin"])
        for prefix in ("news", "reddit"):
            if any(c.startswith(prefix) for c in cols):
                d = d[d[f"{prefix}_n"] >= min_mentions]
        if len(d) < 15 or d["y"].nunique() < 2 or d["y"].value_counts().min() < 5:
            models[name] = {"n": int(len(d)), "note": "too few races for five-fold CV"}
            continue
        X, y, margin = d[cols].to_numpy(float), d["y"].to_numpy(), d["margin"].to_numpy(float)
        res = {"features": cols, "winner": _clf_metrics(y, _cv_classify(X, y)),
               "margin": _reg_metrics(margin, _cv_regress(X, margin))}
        # The same races scored with the baseline alone, for a like-for-like comparison.
        if name != "baseline_prior_margin":
            b = d.dropna(subset=["prior_margin"])      # special elections have no same-seat prior
            if len(b) >= 15 and b["y"].value_counts().min() >= 5:
                Xb, yb, mb = b[["prior_margin"]].to_numpy(float), b["y"].to_numpy(), b["margin"].to_numpy(float)
                res["baseline_on_same_races"] = {"winner": _clf_metrics(yb, _cv_classify(Xb, yb)),
                                                 "margin": _reg_metrics(mb, _cv_regress(Xb, mb))}
        models[name] = res
    out["cross_validated_models"] = models

    # ---- 3. social sentiment vs swing (and margin) ------------------------------
    social = {}
    for name, prefix in (("reddit_stance_diff", "reddit"), ("reddit_stance_score_diff", "redditc"),
                         ("news_sentiment_diff", "news")):
        base_prefix = "reddit" if prefix.startswith("reddit") else "news"
        s = subset(base_prefix)
        if f"{prefix}_diff" in s and len(s) >= 5:
            social[name] = {"vs_swing": correlation(s[f"{prefix}_diff"], s["swing"]),
                            "vs_margin": correlation(s[f"{prefix}_diff"], s["margin"])}
    out["sentiment_vs_swing"] = social
    return out
