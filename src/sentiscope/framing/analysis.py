"""Media framing across outlets (Section 3.3.2 of the progress report).

Each headline gets a primary and a secondary frame from the 15 Media Frames
Corpus categories (Card et al., 2015). We then compare the distribution of
primary frames between outlets, restricted to races that at least two outlets
covered, so differences are less likely to come from covering different events.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from ..models import FRAMES, ZeroShot


def label_frames(news: pd.DataFrame, zero: ZeroShot | None = None, log=print) -> pd.DataFrame:
    """Add primary_frame / secondary_frame to each distinct (outlet, headline)."""
    zero = zero or ZeroShot()
    out = news.dropna(subset=["headline", "outlet"]).drop_duplicates(subset=["outlet", "headline"]).copy()
    if not len(out):
        return out
    primary, secondary, probs = zero.frames(out["headline"].tolist())
    out["primary_frame"], out["secondary_frame"] = primary, secondary
    out["frame_confidence"] = np.round(probs.max(axis=1), 4)
    log(f"  framed {len(out)} headlines")
    return out


def matched_races(framed: pd.DataFrame, min_outlets: int = 2) -> pd.DataFrame:
    """Keep headlines about races covered by at least `min_outlets` outlets."""
    coverage = framed.groupby("race_id")["outlet"].nunique()
    return framed[framed["race_id"].isin(coverage[coverage >= min_outlets].index)]


def frame_distribution(framed: pd.DataFrame) -> pd.DataFrame:
    """Outlet x frame table of shares (rows sum to 1)."""
    counts = pd.crosstab(framed["outlet"], framed["primary_frame"])
    counts = counts.reindex(columns=[f for f in FRAMES if f in counts.columns])
    return counts.div(counts.sum(axis=1), axis=0)


def compare_outlets(framed: pd.DataFrame, min_headlines: int = 20) -> dict:
    """Chi-square test of frame-by-outlet independence and pairwise Jensen-Shannon distances."""
    counts = pd.crosstab(framed["outlet"], framed["primary_frame"])
    counts = counts[counts.sum(axis=1) >= min_headlines]
    result: dict = {"headlines_per_outlet": counts.sum(axis=1).astype(int).to_dict(),
                    "races": int(framed["race_id"].nunique())}
    if counts.shape[0] < 2:
        result["note"] = f"fewer than two outlets with at least {min_headlines} headlines"
        return result
    # Pool rare frames so expected counts are not tiny.
    common = counts.columns[counts.sum(axis=0) >= 5 * counts.shape[0]]
    pooled = counts[common].copy()
    rest = counts.drop(columns=common).sum(axis=1)
    if rest.sum() > 0:
        pooled["(other frames pooled)"] = rest
    if pooled.shape[1] >= 2:
        chi2, p, dof, _ = stats.chi2_contingency(pooled)
        n = pooled.to_numpy().sum()
        result["chi_square"] = {
            "chi2": round(float(chi2), 2), "dof": int(dof), "p_value": float(f"{p:.4g}"),
            "cramers_v": round(float(np.sqrt(chi2 / (n * (min(pooled.shape) - 1)))), 3),
            "frames_tested": list(pooled.columns)}
    shares = counts.div(counts.sum(axis=1), axis=0)
    result["jensen_shannon_distance"] = {
        f"{a} vs {b}": round(float(jensenshannon(shares.loc[a], shares.loc[b], base=2)), 3)
        for a, b in combinations(shares.index, 2)}
    result["top_frames"] = {o: {k: round(float(v), 3) for k, v in shares.loc[o].sort_values(ascending=False).head(4).items()}
                            for o in shares.index}
    return result
