from pathlib import Path

import numpy as np
import pytest
from test_joint_consistency_clip_graph import inputs

from cuhkx.canonical_relational_clip_graph import CanonicalRelationalClipGraphReranker as Graph
from cuhkx.canonical_relational_clip_graph import candidate_mapping

WEIGHTS = Path(__file__).resolve().parents[1] / (
    "artifacts/clip_graph/robust_v2_research/weights/fold_0.npz"
)


@pytest.fixture(autouse=True)
def graph_weights(tmp_path, monkeypatch):
    """Exercise graph invariants even without competition checkpoints."""
    if WEIGHTS.exists():
        return
    from cuhkx.robust_relational_clip_graph import FEATURE_VERSION

    path = tmp_path / "synthetic.npz"
    rng = np.random.default_rng(42)
    np.savez(
        path,
        feature_version=FEATURE_VERSION,
        w1=rng.normal(0, 0.01, (32, 24)),
        b1=np.zeros(32),
        w2=rng.normal(0, 0.01, (1, 32)),
        b2=np.zeros(1),
    )
    monkeypatch.setitem(globals(), "WEIGHTS", path)


@pytest.mark.parametrize("question", ["single", "multi", "combo"])
def test_reordered_duplicate_does_not_add_evidence(question):
    df, ev = inputs()
    baseline = Graph(df, ev, weights=WEIGHTS).rerank()
    order = [2, 0, 3, 1]
    df.loc["duplicate"] = df.loc[question]
    df.loc["duplicate", list("ABCD")] = df.loc[question, list("ABCD")].to_numpy()[order]
    category = df.at[question, "category"]
    mapping = candidate_mapping(category, order)
    key = "parent_set_scores" if category == "multi" else "parent_logits"
    ev["duplicate"] = {key: ev[question][key][mapping]}
    result = Graph(df, ev, weights=WEIGHTS).rerank()
    assert result["duplicate"]["deduplicated_to"] == question
    for q in baseline:
        assert result[q]["prediction"] == baseline[q]["prediction"]
    assert mapping[result["duplicate"]["prediction"]] == baseline[question]["prediction"]
    np.testing.assert_array_equal(result["duplicate"][key], ev["duplicate"][key])


def test_mask_missing_option_even_when_given_finite_score():
    df, ev = inputs()
    df.at["single", "A"] = ""
    ev["single"]["parent_logits"][0] = 100
    out = Graph(df, ev, weights=WEIGHTS).rerank()
    assert out["single"]["prediction"] != 0
    assert np.isneginf(out["single"]["adjusted_logits"][0])


def test_new_vocabulary_and_question_order():
    df, ev = inputs()
    baseline = Graph(df, ev, weights=WEIGHTS).rerank()
    for letter in "ABCD":
        for before, after in (
            ("open door", "zebra action"),
            ("close door", "apple action"),
            ("sit down", "unknown action"),
            ("stand up", "novel action"),
        ):
            df[letter] = df[letter].str.replace(before, after, regex=False)
    out = Graph(df.iloc[::-1], dict(reversed(list(ev.items()))), weights=WEIGHTS).rerank()
    for q in baseline:
        assert out[q]["prediction"] == baseline[q]["prediction"]
