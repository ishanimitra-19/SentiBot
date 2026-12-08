import numpy as np

from sentiscope.models import emotions as E
from sentiscope.models.emotion import valence_from_probs
from sentiscope.stats import modified_z, summarize, tukey_fences, verdict

LABELS = E.LABELS


def _probs(label, p=0.9):
    row = np.full(len(LABELS), 0.01)
    row[LABELS.index(label)] = p
    return row


def test_valence_sign_and_range():
    probs = np.array([_probs("joy"), _probs("anger"), _probs("neutral"), _probs("curiosity")])
    v = valence_from_probs(probs, LABELS)
    assert v[0] > 0.5 and v[1] < -0.5 and abs(v[2]) < 0.05 and abs(v[3]) < 0.05
    assert np.all(np.abs(v) <= 1)


def test_summarize_mean_median_mode_and_outliers():
    labels = ["anger"] * 12 + ["neutral"] * 6 + ["joy"] * 2 + ["fear"]
    probs = np.array([_probs(l) for l in labels])
    valence = valence_from_probs(probs, LABELS)
    s = summarize(valence, labels, labels, probs.max(axis=1), probs, LABELS, scores=[1] * len(labels))
    assert s["n"] == 21
    assert s["emotion"]["mode"] == "anger" and s["emotion"]["mode_excluding_neutral"] == "anger"
    assert s["emotion"]["expressed_counts"] == {"anger": 12, "joy": 2, "fear": 1}
    assert s["emotion"]["posts_expressing_an_emotion"] == 15
    assert s["valence"]["median"] < 0 and s["valence"]["mean"] < 0
    assert s["valence"]["mean_ci95"][0] <= s["valence"]["mean"] <= s["valence"]["mean_ci95"][1]
    assert s["verdict"] == "mostly negative"
    assert s["valence"]["mode_band"] == "very negative"
    # the two joyful posts sit far above the crowd
    joyful = {i for i, l in enumerate(labels) if l == "joy"}
    assert joyful <= set(s["outliers"]["most_positive"])


def test_tukey_and_modified_z_flag_a_planted_outlier():
    values = np.array([0.0, 0.01, -0.02, 0.03, 0.02, -0.01, 0.0, 0.01, 0.95])
    low, high = tukey_fences(values)
    assert values[-1] > high and low < values.min()
    assert abs(modified_z(values)[-1]) > 3.5


def test_verdict_labels():
    assert verdict(0.1, 0.5, 0.4) == "mostly negative"
    assert verdict(0.5, 0.1, 0.4) == "mostly positive"
    assert verdict(0.3, 0.3, 0.4) == "evenly split"
    assert verdict(0.05, 0.1, 0.85).startswith("mostly neutral")
