"""Ticker and election-term extraction for r/wallstreetbets comments.

The universe is a fixed list of liquid, heavily discussed U.S. stocks and
sector ETFs, chosen before looking at any sentiment or returns. A ticker is
recognised from a cashtag ($NVDA), from its upper-case symbol when that symbol
is not an everyday word, from a lower-case symbol on a short safe list, or from
an unambiguous company name.
"""
from __future__ import annotations

import re

UNIVERSE: dict[str, str] = {
    # index and sector ETFs
    "SPY": "Index ETF", "QQQ": "Index ETF", "IWM": "Index ETF", "DIA": "Index ETF",
    "XLE": "Energy ETF", "XLF": "Financials ETF", "XLV": "Health care ETF", "XLK": "Technology ETF",
    "XLI": "Industrials ETF", "XLU": "Utilities ETF", "XLP": "Staples ETF", "XLY": "Discretionary ETF",
    "ITA": "Defense ETF", "TAN": "Solar ETF", "SMH": "Semiconductor ETF", "KRE": "Regional banks ETF",
    "GLD": "Gold ETF", "TLT": "Treasuries ETF",
    # mega-cap tech and semiconductors
    "NVDA": "Semiconductors", "AMD": "Semiconductors", "INTC": "Semiconductors", "MU": "Semiconductors",
    "AVGO": "Semiconductors", "TSM": "Semiconductors", "SMCI": "Hardware", "AAPL": "Technology",
    "MSFT": "Technology", "GOOGL": "Technology", "AMZN": "Technology", "META": "Technology",
    "NFLX": "Technology", "ORCL": "Technology", "CRM": "Technology", "PLTR": "Technology",
    "TSLA": "Autos", "RIVN": "Autos", "GM": "Autos",
    # retail favourites, fintech, crypto-linked
    "GME": "Retail", "AMC": "Media", "HOOD": "Fintech", "COIN": "Fintech", "SOFI": "Fintech",
    "MSTR": "Crypto-linked", "MARA": "Crypto-linked", "PYPL": "Fintech", "RDDT": "Technology",
    # financials, energy, defense, health, industrials, consumer
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials", "WFC": "Financials",
    "XOM": "Energy", "CVX": "Energy", "OXY": "Energy",
    "LMT": "Defense", "RTX": "Defense", "NOC": "Defense", "BA": "Industrials",
    "UNH": "Health care", "PFE": "Health care", "LLY": "Health care", "MRNA": "Health care",
    "DIS": "Media", "WMT": "Consumer", "COST": "Consumer", "NKE": "Consumer", "SBUX": "Consumer",
    "UBER": "Technology", "DJT": "Media",
}

# Symbols that are ordinary words: recognised only with a cashtag.
CASHTAG_ONLY = {"GM", "BA", "GS", "MU", "DIS", "COST", "COIN", "HOOD", "META", "TAN", "ITA", "DIA", "CRM"}
# Symbols people type in lower case and that are not English words.
SAFE_LOWER = {"spy", "qqq", "nvda", "tsla", "amd", "pltr", "aapl", "msft", "googl", "amzn", "nflx",
              "gme", "amc", "intc", "smci", "mstr", "sofi", "avgo", "iwm", "tlt", "rddt", "unh"}
COMPANY_NAMES = {
    "nvidia": "NVDA", "tesla": "TSLA", "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL",
    "alphabet": "GOOGL", "amazon": "AMZN", "netflix": "NFLX", "palantir": "PLTR", "gamestop": "GME",
    "intel": "INTC", "micron": "MU", "broadcom": "AVGO", "coinbase": "COIN", "robinhood": "HOOD",
    "boeing": "BA", "disney": "DIS", "oracle": "ORCL", "walmart": "WMT", "costco": "COST",
    "microstrategy": "MSTR", "supermicro": "SMCI", "exxon": "XOM", "chevron": "CVX",
    "lockheed": "LMT", "unitedhealth": "UNH", "pfizer": "PFE", "moderna": "MRNA", "nike": "NKE",
    "starbucks": "SBUX", "reddit": "RDDT", "salesforce": "CRM", "paypal": "PYPL",
}

ELECTION_TERMS = ["election", "elections", "midterm", "midterms", "vote", "votes", "voting", "voters",
                  "ballot", "senate", "congress", "democrat", "democrats", "dems", "republican",
                  "republicans", "gop", "trump", "polls", "polling", "polymarket", "kalshi",
                  "blue wave", "red wave"]

_CASHTAG = re.compile(r"\$([A-Za-z]{1,5})\b")
_UPPER = re.compile(r"(?<![A-Za-z$])([A-Z]{2,5})(?![A-Za-z])")
_LOWER = re.compile(r"(?<![A-Za-z$])([a-z]{3,5})(?![A-Za-z])")
_NAME = re.compile(r"(?<![a-z])(" + "|".join(sorted(COMPANY_NAMES, key=len, reverse=True)) + r")(?![a-z])")
_ELECTION = re.compile(r"(?<![a-z])(" + "|".join(re.escape(t) for t in ELECTION_TERMS) + r")(?![a-z])")


def extract_tickers(text: str) -> list[str]:
    """Universe tickers mentioned in a comment (each at most once)."""
    found: list[str] = []
    for sym in _CASHTAG.findall(text):
        if sym.upper() in UNIVERSE:
            found.append(sym.upper())
    for sym in _UPPER.findall(text):
        if sym in UNIVERSE and sym not in CASHTAG_ONLY:
            found.append(sym)
    for sym in _LOWER.findall(text):
        if sym in SAFE_LOWER:
            found.append(sym.upper())
    for name in _NAME.findall(text.lower()):
        found.append(COMPANY_NAMES[name])
    return list(dict.fromkeys(found))


def mentions_election(text: str) -> bool:
    return bool(_ELECTION.search(text.lower()))
