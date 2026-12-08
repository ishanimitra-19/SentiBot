import numpy as np
import pandas as pd

from sentiscope.market import backtest
from sentiscope.market.tickers import extract_tickers, mentions_election
from sentiscope.market.wsb import before_cutoff


def test_ticker_extraction():
    assert extract_tickers("NVDA calls printing, $gm puts, tesla is cooked") == ["GM", "NVDA", "TSLA"]
    assert extract_tickers("I think GM is a word here and so is COST") == []          # cashtag-only symbols
    assert extract_tickers("loading spy puts before cpi") == ["SPY"]
    assert extract_tickers("YOLO DD on nothing in particular") == []


def test_election_terms():
    assert mentions_election("if the Senate flips we moon")
    assert not mentions_election("my devotee friend bought calls")                      # 'vote' inside a word


def test_cutoff_uses_new_york_time():
    # 2026-10-01 15:00 and 16:00 New York time (EDT, UTC-4)
    ts = pd.Series([pd.Timestamp("2026-10-01 19:00", tz="UTC").timestamp(),
                    pd.Timestamp("2026-10-01 20:00", tz="UTC").timestamp()])
    assert before_cutoff(ts, pd.Series(["2026-10-01", "2026-10-01"])).tolist() == [True, False]


def _synthetic(n_days=60, n_tickers=8, signal=0.004, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-08-03", periods=n_days + 1).strftime("%Y-%m-%d")
    tickers = [f"T{i}" for i in range(n_tickers)]
    score = pd.DataFrame(rng.normal(0, 1, (n_days + 1, n_tickers)), index=days, columns=tickers)
    returns = signal * score + rng.normal(0, 0.01, score.shape)        # next-day return follows the score
    prices = 100 * (1 + returns.shift(1).fillna(0)).cumprod()
    prices["SPY"] = 100 * (1 + pd.Series(rng.normal(0.0003, 0.008, n_days + 1), index=days)).cumprod()
    ticks = score.stack().rename("score").reset_index()
    ticks.columns = ["date", "ticker", "score"]
    ticks["mentions"], ticks["score_vader"], ticks["score_unweighted"] = 10, ticks["score"] * 0.5, ticks["score"]
    ctx = pd.DataFrame({"date": days, "n_comments": 200, "mood": 0.0, "election_share": 0.05, "election_sent": 0.0})
    return ticks, ctx, prices


def test_backtest_finds_a_planted_signal_and_respects_the_split():
    ticks, ctx, prices = _synthetic()
    panel = backtest.build_panel(ticks, ctx, prices, "2026-11-03")
    res = backtest.run_backtest(panel, prices)
    assert res["split"]["train"][1] < res["split"]["validation"][0] <= res["split"]["validation"][1] < res["split"]["test"][0]
    assert res["test_metrics"]["rule"]["cumulative_return"] > 0
    assert res["signal_information"]["mean_daily_rank_ic"] > 0.1
    assert set(res["test_metrics"]) == {"rule", "model", "model+election", "buy_and_hold"}


def test_backtest_no_signal_is_near_zero_information():
    ticks, ctx, prices = _synthetic(signal=0.0, seed=3)
    panel = backtest.build_panel(ticks, ctx, prices, "2026-11-03")
    res = backtest.run_backtest(panel, prices)
    assert abs(res["signal_information"]["mean_daily_rank_ic"]) < 0.1


def test_metrics_and_costs():
    daily = pd.Series([0.01, -0.005, 0.02, 0.0])
    m = backtest.metrics(daily)
    assert m["days"] == 4 and m["hit_rate"] == 0.5 and m["max_drawdown"] <= 0
    assert backtest.metrics(pd.Series([-0.10, 0.0]))["max_drawdown"] == -0.1      # a first-day loss is a drawdown
    panel = pd.DataFrame({"date": ["d"] * 4, "ticker": list("ABCD"), "mentions": 5,
                          "score": [1, 2, 3, 4], "fwd_return": [-0.02, 0.0, 0.0, 0.02]})
    gross = backtest.long_short_returns(panel, "score", 1, 1).iloc[0]
    net = backtest.long_short_returns(panel, "score", 1, 1, cost_bps=5).iloc[0]
    assert abs(gross - 0.02) < 1e-12 and abs(net - (0.02 - 0.001)) < 1e-12
