"""Fususu-inspired independent-evidence graph for Emotion questions."""

from __future__ import annotations

import numpy as np


class FususuSparseClipGraphV5:
    """Fuse visual, generic-text, and spectral-IMU option evidence.

    The three weights are global and must be selected with out-of-fold
    predictions. Inputs are option probabilities in the row's original ABCD
    coordinates, making the decoder equivariant to option permutations.
    """

    version = "fususu_sparse_clip_graph_v5"

    def __init__(self, weights=(0.425, 0.129375, 0.445625), epsilon=1e-8):
        self.weights = np.asarray(weights, dtype=float)
        self.epsilon = float(epsilon)
        if self.weights.shape != (3,) or not np.isfinite(self.weights).all():
            raise ValueError("weights must contain three finite values")
        if (self.weights < 0).any() or not np.isclose(self.weights.sum(), 1.0):
            raise ValueError("weights must be nonnegative and sum to one")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")

    def fuse(self, visual, generic, imu, option_mask=None):
        """Combine three length-four probability vectors in original A–D order.

        True mask entries are available answers. The result contains a zero-based
        prediction, normalized adjusted_probs and the corresponding adjusted_logits.
        Masked options get zero probability even when a source assigns them mass.
        """
        sources = [np.asarray(value, dtype=float) for value in (visual, generic, imu)]
        if any(value.shape != (4,) for value in sources):
            raise ValueError("each evidence source must contain four option probabilities")
        if any(not np.isfinite(value).all() or (value < 0).any() for value in sources):
            raise ValueError("probabilities must be finite and nonnegative")
        mask = np.ones(4, dtype=bool) if option_mask is None else np.asarray(option_mask, bool)
        if mask.shape != (4,) or not mask.any():
            raise ValueError("option_mask must make at least one option available")
        score = sum(
            weight * np.log(np.maximum(probability, self.epsilon))
            for weight, probability in zip(self.weights, sources, strict=True)
        )
        score[~mask] = -np.inf
        probability = np.exp(score - np.max(score))
        probability /= probability.sum()
        return {
            "prediction": int(np.argmax(probability)),
            "adjusted_probs": probability,
            "adjusted_logits": score,
            "graph_version": self.version,
        }
