import pandas as pd
import pytest

from sentiscope.evaluation import annotation
from sentiscope.evaluation.goemotions import gold_polarity
from sentiscope.framing.analysis import compare_outlets, matched_races


def test_gold_polarity_mapping():
    assert gold_polarity(["joy", "curiosity"]) == "positive"
    assert gold_polarity(["anger"]) == "negative"
    assert gold_polarity(["neutral"]) == "neutral"
    assert gold_polarity(["joy", "anger"]) is None


def test_annotation_roundtrip(tmp_path):
    items = pd.DataFrame({"source": ["news"] * 30 + ["reddit"] * 30, "target": "X",
                          "text": [f"text {i}" for i in range(60)],
                          "model_sentiment": ["positive", "neutral", "negative"] * 20})
    sheet_path = annotation.sample(items, n=40, out_dir=tmp_path)
    sheet = pd.read_csv(sheet_path)
    assert len(sheet) == 40 and "model_sentiment" not in sheet.columns      # annotators work blind
    key = pd.read_csv(tmp_path / "model_key.csv")
    sheet["sentiment_annotator_1"] = key["model_sentiment"]
    sheet["sentiment_annotator_2"] = key["model_sentiment"]
    sheet.to_csv(sheet_path, index=False)
    report = annotation.score(tmp_path)
    assert report["sentiment"]["cohens_kappa_between_annotators"] == 1.0
    assert report["sentiment"]["model_vs_annotator_1"]["accuracy"] == 1.0


def test_framing_comparison_detects_a_difference():
    rows = []
    for outlet, frames in (("CNN", ["Political"] * 40 + ["Economic"] * 10),
                           ("Fox News", ["Political"] * 10 + ["Economic"] * 40)):
        rows += [{"race_id": "TX-SEN", "outlet": outlet, "headline": f"{outlet} {i}", "primary_frame": f}
                 for i, f in enumerate(frames)]
    rows.append({"race_id": "WY-SEN", "outlet": "CNN", "headline": "solo", "primary_frame": "Political"})
    framed = pd.DataFrame(rows)
    matched = matched_races(framed)
    assert set(matched["race_id"]) == {"TX-SEN"}
    res = compare_outlets(matched)
    assert res["chi_square"]["p_value"] < 0.001
    assert res["jensen_shannon_distance"]["CNN vs Fox News"] > 0.3


def test_app_starts_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    from pathlib import Path
    app = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"),
                                    default_timeout=60)
    app.run()
    assert not app.exception
    assert any("SentiBot" in m.value for m in app.markdown)      # logo + name header
