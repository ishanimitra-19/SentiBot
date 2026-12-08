"""Daily adjusted closing prices from Yahoo Finance's public chart endpoint."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import DATA_DIR
from ..http import FetchError, get_json
from ..schema import to_epoch

PRICES_CSV = DATA_DIR / "market" / "prices.csv"
ENDPOINT = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"


def fetch_prices(symbols: list[str], since: str, until: str, path: Path = PRICES_CSV,
                 log=print) -> pd.DataFrame:
    """Wide table: one row per trading day, one column of adjusted closes per symbol."""
    series = {}
    for sym in symbols:
        try:
            data = get_json(ENDPOINT.format(symbol=sym),
                            {"period1": to_epoch(since), "period2": to_epoch(until) + 86400,
                             "interval": "1d", "events": "div,split"}, ttl=None, retries=3, budget=60)
            res = data["chart"]["result"][0]
            days = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
            series[sym] = pd.Series(res["indicators"]["adjclose"][0]["adjclose"],
                                    index=days.strftime("%Y-%m-%d"))
        except (FetchError, KeyError, TypeError, IndexError) as exc:
            log(f"  {sym}: no prices ({str(exc)[:60]})")
    prices = pd.DataFrame(series).sort_index()
    prices.index.name = "date"
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)
    return prices


def load_prices(path: Path = PRICES_CSV) -> pd.DataFrame:
    return pd.read_csv(path, index_col="date")


def next_day_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return from the close of day t to the close of day t+1, indexed by t."""
    return prices.shift(-1) / prices - 1.0
