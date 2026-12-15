import numpy as np
import pandas as pd
import pytest

from cuhkx.window_evidence_clip_graph import (
    WindowEvidenceClipGraphRefiner,
    window_relative_features,
)


def test_features_follow_option_permutations():
    rng = np.random.default_rng(42)
    video, text = rng.normal(size=(4, 12, 8)), rng.normal(size=(4, 8))
    order = [2, 0, 3, 1]
    expected = window_relative_features(video, text)
    actual = window_relative_features(video, text[order])
    np.testing.assert_allclose(actual, expected[order], atol=2e-6)


def test_unavailable_text_does_not_change_valid_features():
    rng = np.random.default_rng(42)
    video, text = rng.normal(size=(4, 12, 8)), rng.normal(size=(4, 8))
    mask = [True, True, True, False]
    expected = window_relative_features(video, text, mask)
    text[3] = rng.normal(size=8) * 100
    np.testing.assert_allclose(window_relative_features(video, text, mask), expected)
    assert not expected[3].any()


def test_all_missing_sensor_windows_are_finite():
    result = window_relative_features(np.zeros((4, 12, 8)), np.ones((4, 8)))
    assert result.shape == (4, 30)
    assert not result.any()


def test_refinement_is_permutation_safe_and_preserves_base(tmp_path):
    path = tmp_path / "weights.npz"
    np.savez(path, weight=np.ones((1, 31)), bias=np.zeros(1))
    model = WindowEvidenceClipGraphRefiner(weights=path)
    df = pd.DataFrame(
        [dict(category="emotion", A="new manner", B="another manner", C="third", D="")], index=["q"]
    )
    ev = {"q": {"parent_probs": np.array([0.2, 0.4, 0.3, 0.1]), "prediction": 1}}
    features = {"q": np.arange(120, dtype=np.float32).reshape(4, 30) / 100}
    original = model.rerank(df, ev, features)
    assert original["q"]["prediction"] != 3
    order = [2, 0, 3, 1]
    new_df = df.copy()
    new_df[list("ABCD")] = df[list("ABCD")].to_numpy()[:, order]
    permuted = model.rerank(
        new_df, {"q": {"parent_probs": ev["q"]["parent_probs"][order]}}, {"q": features["q"][order]}
    )
    assert order[permuted["q"]["prediction"]] == original["q"]["prediction"]
    assert ev["q"]["prediction"] == 1
    np.testing.assert_array_equal(original["q"]["parent_probs"], ev["q"]["parent_probs"])
    assert model.rerank(df, ev, {})["q"]["prediction"] == 1


def test_nonfinite_inputs_rejected():
    with pytest.raises(ValueError, match="Nonfinite"):
        window_relative_features(np.full((4, 12, 8), np.nan), np.ones((4, 8)))
