"""Race table: who ran, who won, by how much, and how the seat voted last time.

Results are read from the race-summary tables on Wikipedia's election pages
(one request per page, cached). They are PROVISIONAL: check them against
certified state returns (or the MIT Election Lab files) before publishing.
A hand-made CSV with the same columns can be used instead of the scraper.

Columns of the race table
    race_id        e.g. TX-SEN, AZ-GOV, OH-SEN-S (special)
    state, office  office is 'Senate' or 'Governor'
    dem, rep       the two leading candidates, by side
    dem_pct, rep_pct
    margin         dem_pct - rep_pct (percentage points; positive = Democratic win)
    winner         'D' or 'R'
    prior_margin   same definition, previous election for the same seat
    swing          margin - prior_margin
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd

from ..config import DATA_DIR
from ..http import get_json

WIKI_API = "https://en.wikipedia.org/w/api.php"
PAGES = {
    ("Senate", 2026): "2026_United_States_Senate_elections",
    ("Senate", 2020): "2020_United_States_Senate_elections",
    ("Governor", 2026): "2026_United_States_gubernatorial_elections",
    ("Governor", 2022): "2022_United_States_gubernatorial_elections",
}
PRIOR_YEAR = {"Senate": 2020, "Governor": 2022}
RACES_CSV = DATA_DIR / "election" / "races.csv"

STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
    "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC",
    "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT",
    "Virginia": "VA", "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}
_CAND = re.compile(r"▌\s*([^()▌%]+?)\s*\(([^)]+)\)\s*([\d.]+)\s*%")
_SUFFIX = {"jr.", "jr", "sr.", "sr", "ii", "iii", "iv"}


def surname(name: str) -> str:
    parts = [p for p in re.sub(r"\[.*?\]", "", name).split() if p.lower().strip(",") not in _SUFFIX]
    return parts[-1].strip(",") if parts else name


def _side(party: str) -> str:
    p = party.lower()
    if p.startswith("democrat") or p in {"dfl", "democratic–npl", "democratic-npl"}:
        return "D"
    if p.startswith("republican"):
        return "R"
    return "O"


def parse_candidates(cell: str) -> list[dict]:
    out = []
    for name, party, pct in _CAND.findall(str(cell)):
        name = re.sub(r"\[.*?\]", "", name).strip()
        out.append({"name": name, "party": party.strip(), "side": _side(party), "pct": float(pct)})
    return sorted(out, key=lambda c: -c["pct"])


def _two_sides(cands: list[dict]) -> tuple[dict, dict] | None:
    """Top two finishers as (D side, R side). None if it is not a D-versus-R contest.

    An independent facing a Republican is treated as the Democratic-side
    candidate (and the reverse), which is how these races are usually scored.
    """
    if len(cands) < 2:
        return None
    a, b = cands[0], cands[1]
    sides = {a["side"], b["side"]}
    if sides == {"D", "R"}:
        return (a, b) if a["side"] == "D" else (b, a)
    if sides == {"O", "R"}:
        return (a, b) if a["side"] == "O" else (b, a)
    if sides == {"O", "D"}:
        return (a, b) if a["side"] == "D" else (b, a)
    return None


def fetch_page_tables(page: str) -> list[pd.DataFrame]:
    data = get_json(WIKI_API, {"action": "parse", "page": page, "prop": "text",
                               "format": "json", "formatversion": 2}, ttl=None, retries=6)
    return pd.read_html(io.StringIO(data["parse"]["text"]))


def parse_summary_tables(tables: list[pd.DataFrame], office: str) -> pd.DataFrame:
    """Rows of every 'State ... Candidates' summary table on a page."""
    rows = []
    for t in tables:
        cols = [" ".join(dict.fromkeys(map(str, c))) if isinstance(c, tuple) else str(c) for c in t.columns]
        cand_col = next((i for i, c in enumerate(cols) if c.startswith("Candidates")), None)
        state_col = next((i for i, c in enumerate(cols) if c.startswith("State")), None)
        if cand_col is None or state_col is None or len(t) < 2:
            continue
        status_col = next((i for i, c in enumerate(cols) if c.startswith(("Status", "Results"))), None)
        for _, r in t.iterrows():
            raw_state = re.sub(r"\[.*?\]", "", str(r.iloc[state_col])).strip()
            special = "special" in raw_state.lower() or "(Class" in raw_state
            state = next((s for s in sorted(STATE_ABBR, key=len, reverse=True) if raw_state.startswith(s)), None)
            if not state:
                continue
            pair = _two_sides(parse_candidates(r.iloc[cand_col]))
            if not pair:
                continue
            d, rep = pair
            rows.append({
                "state": state, "office": office, "special": special,
                "dem": d["name"], "dem_party": d["party"], "dem_pct": d["pct"],
                "rep": rep["name"], "rep_party": rep["party"], "rep_pct": rep["pct"],
                "margin": round(d["pct"] - rep["pct"], 2),
                "winner": "D" if d["pct"] > rep["pct"] else "R",
                "status": str(r.iloc[status_col]) if status_col is not None else "",
            })
    return pd.DataFrame(rows)


def build_races(offices: tuple[str, ...] = ("Senate", "Governor"), year: int = 2026,
                tables: dict | None = None) -> pd.DataFrame:
    """Assemble the race table for `year`, with prior-cycle margins for the same seats."""
    frames = []
    for office in offices:
        get = (lambda key: tables[key]) if tables else (lambda key: fetch_page_tables(PAGES[key]))
        cur = parse_summary_tables(get((office, year)), office)
        cur = cur.drop_duplicates(subset=["state", "special"], keep="first")
        try:
            prior = parse_summary_tables(get((office, PRIOR_YEAR[office])), office)
            prior = prior[~prior["special"]].drop_duplicates(subset=["state"], keep="first")
            prior_margin = prior.set_index("state")["margin"]
        except Exception:
            prior_margin = pd.Series(dtype=float)
        # A special election fills a seat from a different class, so the regular
        # prior-cycle race in that state is not the same seat: leave it missing.
        cur["prior_margin"] = [None if sp else prior_margin.get(st) for st, sp in zip(cur["state"], cur["special"])]
        tag = "SEN" if office == "Senate" else "GOV"
        cur["race_id"] = [f"{STATE_ABBR[st]}-{tag}{'-S' if sp else ''}" for st, sp in zip(cur["state"], cur["special"])]
        frames.append(cur)
    races = pd.concat(frames, ignore_index=True)
    races["prior_margin"] = pd.to_numeric(races["prior_margin"], errors="coerce")
    races["swing"] = (races["margin"] - races["prior_margin"]).round(2)
    cols = ["race_id", "state", "office", "special", "dem", "rep", "dem_party", "rep_party",
            "dem_pct", "rep_pct", "margin", "winner", "prior_margin", "swing", "status"]
    return races[cols].sort_values("race_id").reset_index(drop=True)


def load_races(path: Path | None = None) -> pd.DataFrame:
    path = path or RACES_CSV
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `sentibot election races` first.")
    return pd.read_csv(path)


def save_races(races: pd.DataFrame, path: Path | None = None) -> Path:
    path = path or RACES_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    races.to_csv(path, index=False)
    return path
