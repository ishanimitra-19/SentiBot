import numpy as np
import pandas as pd

from sentiscope.election import races
from sentiscope.election.collect import mentions
from sentiscope.election.predict import run_election_experiments


def test_parse_candidates_and_sides():
    cell = "▌ Dan Sullivan (Republican) 53.9% ▌Al Gross (Independent) 41.2% ▌John Howe (AKIP) 4.7%"
    cands = races.parse_candidates(cell)
    assert [c["name"] for c in cands] == ["Dan Sullivan", "Al Gross", "John Howe"]
    d, r = races._two_sides(cands)
    assert d["name"] == "Al Gross" and r["name"] == "Dan Sullivan"   # independent scored on the D side
    same_party = races.parse_candidates("▌ A One (Democratic) 55% ▌B Two (Democratic) 45%")
    assert races._two_sides(same_party) is None


def test_summary_table_to_margin():
    table = pd.DataFrame({"State": ["Texas", "Ohio (special)"], "Status": ["x", "y"],
                          "Candidates": ["▌ James Talarico (Democratic) 55.1% ▌Ken Paxton (Republican) 43.0%",
                                         "▌ Jon Husted (Republican) 44.9% ▌Sherrod Brown (Democratic) 50.2%"]})
    out = races.parse_summary_tables([table], "Senate")
    assert out.loc[0, "margin"] == 12.1 and out.loc[0, "winner"] == "D"
    assert bool(out.loc[1, "special"]) and out.loc[1, "dem"] == "Sherrod Brown"
    assert races.surname("John E. Sununu") == "Sununu" and races.surname("Ricky Dale Harrington Jr.") == "Harrington"


def test_ambiguous_surnames_need_context():
    amb = {"jones"}
    kw = dict(state="Alabama", opponent="Tommy Tuberville", ambiguous=amb)
    assert not mentions("Jones is a great quarterback", "Doug Jones", **kw)
    assert mentions("Jones could beat Tuberville", "Doug Jones", **kw)
    assert mentions("Doug Jones is back", "Doug Jones", **kw)
    assert mentions("Tuberville is unpopular", "Tommy Tuberville", state="Alabama", opponent="Doug Jones", ambiguous=amb)


def test_experiments_recover_a_planted_signal():
    rng = np.random.default_rng(0)
    n = 60
    margin = rng.normal(0, 12, n)
    f = pd.DataFrame({
        "race_id": [f"R{i}" for i in range(n)], "margin": margin,
        "winner": np.where(margin > 0, "D", "R"),
        "prior_margin": margin + rng.normal(0, 8, n),
        "news_diff": np.sign(margin) * 0.3 + rng.normal(0, 0.2, n),
        "newsc_diff": margin / 30 + rng.normal(0, 0.2, n),
        "news_log_ratio": rng.normal(0, 0.3, n),
        "news_n": 20, "news_n_D": 10, "news_n_R": 10,
        "newsv_diff": rng.normal(0, 0.2, n), "newsv_n": 20, "newsv_n_D": 10, "newsv_n_R": 10,
    })
    f.loc[0, "prior_margin"] = np.nan                 # a special election: no same-seat prior
    f["swing"] = f["margin"] - f["prior_margin"]
    res = run_election_experiments(f)
    assert res["cross_validated_models"]["news_only"]["baseline_on_same_races"]["winner"]["n"] == n - 1
    assert res["sign_rule"]["news_targeted_sentiment"]["accuracy"] > 0.8
    assert res["cross_validated_models"]["news_only"]["winner"]["accuracy"] > 0.7
    assert res["cross_validated_models"]["news_plus_prior"]["margin"]["pearson_r"] > 0.6
    assert res["sign_rule"]["always_D"]["balanced_accuracy"] == 0.5
