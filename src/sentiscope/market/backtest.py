"""Long/short backtest of the r/wallstreetbets sentiment signal.

Each day t the strategy ranks tickers and holds, from the close of t to the
close of t+1, an equal-weight long book of the top k and an equal-weight short
book of the bottom k (half the capital on each side).

Three rankings are compared:
  rule           rank by the day's upvote-weighted sentiment score;
  model          rank by a ridge regression's predicted next-day return, using
                 sentiment features only;
  model+election the same regression with election context added (share of
                 comments about the election, their sentiment, interactions).

Dates are split chronologically 60/20/20. Models are fitted on the first block,
choices (k, minimum mentions, ridge penalty) are made on the second, and only
the third is reported as the test result. Results are simulated, before
trading costs unless `cost_bps` is set, and are not investment advice.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .prices import next_day_returns

BASE_FEATURES = ["score", "score_vader", "log_mentions", "mood"]
ELECTION_FEATURES = ["election_share", "election_sent", "score_x_election", "post_election"]


@dataclass
class Split:
    train: list[str]
    val: list[str]
    test: list[str]


def chronological_split(dates: list[str], fractions=(0.6, 0.2, 0.2)) -> Split:
    dates = sorted(dates)
    a = int(round(len(dates) * fractions[0]))
    b = int(round(len(dates) * (fractions[0] + fractions[1])))
    return Split(dates[:a], dates[a:b], dates[b:])


def build_panel(ticker_scores: pd.DataFrame, context: pd.DataFrame, prices: pd.DataFrame,
                election_day: str) -> pd.DataFrame:
    """One row per (trading day, ticker) with features and the next-day return."""
    fwd = next_day_returns(prices).stack().rename("fwd_return").reset_index()
    fwd.columns = ["date", "ticker", "fwd_return"]
    panel = ticker_scores.merge(context, on="date", how="left").merge(fwd, on=["date", "ticker"], how="inner")
    panel = panel.dropna(subset=["fwd_return", "score"]).copy()
    panel["log_mentions"] = np.log1p(panel["mentions"])
    panel["score_x_election"] = panel["score"] * panel["election_share"]
    panel["post_election"] = (panel["date"] > election_day).astype(float)
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


def long_short_returns(panel: pd.DataFrame, rank_col: str, k: int, min_mentions: int,
                       cost_bps: float = 0.0) -> pd.Series:
    """Daily return of the long-top-k / short-bottom-k portfolio (0 on days it cannot form)."""
    out = {}
    for day, g in panel.groupby("date"):
        g = g[g["mentions"] >= min_mentions]
        if len(g) < 2 * k:
            out[day] = 0.0
            continue
        g = g.sort_values(rank_col)
        ret = 0.5 * g["fwd_return"].tail(k).mean() - 0.5 * g["fwd_return"].head(k).mean()
        out[day] = ret - 2 * cost_bps / 1e4   # full turnover on both books each day
    return pd.Series(out).sort_index()


def metrics(daily: pd.Series) -> dict:
    daily = daily.dropna()
    if not len(daily):
        return {"days": 0}
    equity = (1 + daily).cumprod()
    peak = np.maximum(equity.cummax(), 1.0)          # the starting capital counts as a peak
    drawdown = (equity / peak - 1).min()
    sd = daily.std(ddof=1) if len(daily) > 1 else 0.0
    return {
        "days": int(len(daily)),
        "cumulative_return": round(float(equity.iloc[-1] - 1), 4),
        "mean_daily_return": round(float(daily.mean()), 5),
        "daily_volatility": round(float(sd), 5),
        "sharpe_annualized": round(float(daily.mean() / sd * np.sqrt(252)), 2) if sd > 0 else None,
        "max_drawdown": round(float(drawdown), 4),
        "hit_rate": round(float((daily > 0).mean()), 3),
        "active_days": int((daily != 0).sum()),
    }


def _fit_predict(panel: pd.DataFrame, features: list[str], train_days: list[str], alpha: float) -> pd.Series:
    train = panel[panel["date"].isin(train_days)]
    scaler = StandardScaler().fit(train[features])
    model = Ridge(alpha=alpha).fit(scaler.transform(train[features]), train["fwd_return"])
    return pd.Series(model.predict(scaler.transform(panel[features])), index=panel.index)


def _sharpe(daily: pd.Series) -> float:
    sd = daily.std(ddof=1)
    return float(daily.mean() / sd) if len(daily) > 1 and sd > 0 else -np.inf


def run_backtest(panel: pd.DataFrame, prices: pd.DataFrame, *, benchmark: str = "SPY",
                 ks=(1, 2, 3), min_mentions_grid=(1, 2, 3), alphas=(1.0, 10.0, 100.0),
                 cost_bps: float = 0.0) -> dict:
    """Select on validation, report on test. Returns metrics and daily test returns."""
    split = chronological_split(sorted(panel["date"].unique()))
    panel = panel.copy()
    in_val, in_test = panel["date"].isin(split.val), panel["date"].isin(split.test)
    results, daily_test, chosen = {}, {}, {}

    def select(rank_cols: dict[tuple, str]):
        """Pick the (config, k, min_mentions) with the best validation Sharpe."""
        best, best_key = -np.inf, None
        for cfg, col in rank_cols.items():
            for k, mm in product(ks, min_mentions_grid):
                s = _sharpe(long_short_returns(panel[in_val], col, k, mm, cost_bps))
                if s > best:
                    best, best_key = s, (cfg, col, k, mm)
        return best_key, best

    # Rule: rank by the raw sentiment score.
    (cfg, col, k, mm), val_sharpe = select({("score",): "score"})
    chosen["rule"] = {"k": k, "min_mentions": mm}
    daily_test["rule"] = long_short_returns(panel[in_test], "score", k, mm, cost_bps)

    # Models: rank by predicted next-day return.
    for name, feats in (("model", BASE_FEATURES), ("model+election", BASE_FEATURES + ELECTION_FEATURES)):
        cols = {}
        for alpha in alphas:
            col = f"pred_{name}_{alpha}"
            panel[col] = _fit_predict(panel, feats, split.train, alpha)
            cols[(alpha,)] = col
        (cfg, col, k, mm), val_sharpe = select(cols)
        chosen[name] = {"alpha": cfg[0], "k": k, "min_mentions": mm, "features": feats}
        daily_test[name] = long_short_returns(panel[in_test], col, k, mm, cost_bps)

    bench = next_day_returns(prices)[benchmark].reindex(split.test).dropna()
    daily_test["buy_and_hold"] = bench
    for name, series in daily_test.items():
        results[name] = metrics(series)

    # Does sentiment rank next-day returns at all? Daily cross-sectional rank correlation.
    ic = pd.Series({day: g["score"].corr(g["fwd_return"], method="spearman")
                    for day, g in panel.groupby("date") if len(g) >= 4 and g["score"].nunique() > 1}).dropna()
    info = {
        "mean_daily_rank_ic": round(float(ic.mean()), 4) if len(ic) else None,
        "ic_t_stat": round(float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))), 2) if len(ic) > 2 else None,
        "ic_days": int(len(ic)),
        "tickers_per_day_median": float(panel.groupby("date")["ticker"].nunique().median()),
        "mentions_per_ticker_day_median": float(panel["mentions"].median()),
    }
    return {
        "split": {"train": [split.train[0], split.train[-1], len(split.train)],
                  "validation": [split.val[0], split.val[-1], len(split.val)],
                  "test": [split.test[0], split.test[-1], len(split.test)]},
        "chosen_on_validation": chosen,
        "test_metrics": results,
        "signal_information": info,
        "cost_bps": cost_bps,
        "daily_test_returns": {k: {d: round(float(v), 6) for d, v in s.items()} for k, s in daily_test.items()},
        "panel_rows": int(len(panel)), "tickers": int(panel["ticker"].nunique()),
    }
