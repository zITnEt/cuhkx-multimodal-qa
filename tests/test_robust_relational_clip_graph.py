from pathlib import Path

import numpy as np
import pytest
from test_joint_consistency_clip_graph import inputs

from cuhkx.robust_relational_clip_graph import RobustRelationalClipGraphReranker as Graph
from cuhkx.robust_relational_clip_graph import numeric_features

WEIGHTS = (
    Path(__file__).resolve().parents[1]
    / "artifacts/clip_graph/robust_v2_research/weights/fold_0.npz"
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


def test_duplicate_invariance_and_identity_rename():
    df, ev = inputs()
    old = Graph(df, ev, weights=WEIGHTS).rerank()
    df.loc["copy"] = df.loc["combo"]
    ev["copy"] = ev["combo"]
    out = Graph(df, ev, weights=WEIGHTS).rerank()
    for q in old:
        assert out[q]["prediction"] == old[q]["prediction"]
    assert out["copy"]["prediction"] == out["combo"]["prediction"]
    assert out["copy"]["deduplicated_to"] == "combo"


def test_unseen_actions_and_option_permutation():
    df, ev = inputs()
    old = Graph(df, ev, weights=WEIGHTS).rerank()
    for letter in "ABCD":
        for before, after in [
            ("open door", "novel action 1"),
            ("close door", "novel action 2"),
            ("sit down", "novel action 3"),
            ("stand up", "novel action 4"),
        ]:
            df[letter] = df[letter].str.replace(before, after, regex=False)
    permutation = [3, 0, 2, 1]
    df.loc["single", list("ABCD")] = df.loc["single", list("ABCD")].to_numpy()[permutation]
    ev["single"]["parent_logits"] = ev["single"]["parent_logits"][permutation]
    df["answer"] = "D"
    out = Graph(df, ev, weights=WEIGHTS).rerank()
    assert permutation[out["single"]["prediction"]] == old["single"]["prediction"]
    for q in ("multi", "combo"):
        assert out[q]["prediction"] == old[q]["prediction"]


def test_numeric_feature_contract_and_mask():
    opts = [tuple(frozenset([str(i)]) for i in range(4)) for _ in range(3)]
    scores = [np.zeros(4), np.zeros(15), np.zeros(4)]
    scores[0][2] = -np.inf
    features, valid = numeric_features(opts, scores, frozenset())
    assert features.shape == (240, 24)
    assert np.isfinite(features).all()
    assert valid.sum() == 180
