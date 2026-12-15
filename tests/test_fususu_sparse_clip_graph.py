import numpy as np
import pytest

from cuhkx.fususu_sparse_clip_graph import FususuSparseClipGraphV5


def test_fuses_three_independent_distributions():
    graph = FususuSparseClipGraphV5(weights=(0.4, 0.2, 0.4))
    result = graph.fuse(
        [0.1, 0.6, 0.2, 0.1],
        [0.1, 0.5, 0.3, 0.1],
        [0.05, 0.8, 0.1, 0.05],
    )
    assert result["prediction"] == 1
    assert result["adjusted_probs"].sum() == pytest.approx(1.0)


def test_option_permutation_equivariance():
    graph = FususuSparseClipGraphV5()
    sources = [
        np.array([0.1, 0.6, 0.2, 0.1]),
        np.array([0.3, 0.2, 0.4, 0.1]),
        np.array([0.1, 0.7, 0.1, 0.1]),
    ]
    original = graph.fuse(*sources)
    order = np.array([2, 0, 3, 1])
    permuted = graph.fuse(*(source[order] for source in sources))
    assert original["prediction"] == order[permuted["prediction"]]
    np.testing.assert_allclose(original["adjusted_probs"][order], permuted["adjusted_probs"])


def test_masks_unavailable_options():
    graph = FususuSparseClipGraphV5()
    result = graph.fuse(*([0.1, 0.2, 0.3, 0.4],) * 3, option_mask=[1, 1, 0, 0])
    assert result["prediction"] == 1
    assert result["adjusted_probs"][2:].sum() == 0
