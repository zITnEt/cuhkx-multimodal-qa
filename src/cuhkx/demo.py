"""An offline, deterministic demonstration with synthetic options and scores."""

import numpy as np
import pandas as pd

from .clip_graph import MULTI_COMBINATIONS
from .fususu_sparse_clip_graph import FususuSparseClipGraphV5
from .joint_consistency_clip_graph import JointConsistencyClipGraphReranker


def action_example():
    actions = ["open door", "close door", "sit down", "stand up"]
    pairs = [
        "open door, sit down",
        "close door, sit down",
        "close door, stand up",
        "stand up, open door",
    ]
    rows = [
        {"category": category, "path": "example-clip", **dict(zip("ABCD", options, strict=True))}
        for category, options in [("single", actions), ("multi", actions), ("combination", pairs)]
    ]
    questions = pd.DataFrame(rows, index=["event", "all", "pair"])
    # The most likely answer to "all" initially omits sitting down.
    set_scores = np.full(15, -3.0)
    set_scores[0] = 0.0
    scores = {
        "event": {"parent_logits": np.array([3.0, 0.0, -4.0, -4.0])},
        "all": {"parent_set_scores": set_scores},
        "pair": {"parent_logits": np.array([6.0, 0.0, -4.0, -4.0])},
    }
    result = JointConsistencyClipGraphReranker(questions, scores).rerank()["all"]

    def describe(index):
        return " + ".join(actions[i] for i in MULTI_COMBINATIONS[index])

    return (
        describe(set_scores.argmax()),
        describe(result["prediction"]),
        result["joint_assignments"],
    )


def emotion_example():
    return FususuSparseClipGraphV5().fuse(
        visual=[0.44, 0.36, 0.15, 0.05],
        generic=[0.30, 0.40, 0.20, 0.10],
        imu=[0.08, 0.72, 0.12, 0.08],
    )


def main():
    before, after, count = action_example()
    print(f"Which actions occurred? ({count} joint assignments)")
    print(f"  Independent answer: {before}")
    print(f"  With related questions: {after}")
    result = emotion_example()
    i = result["prediction"]
    print(f"Emotion: visual A -> fused {'ABCD'[i]} (probability {result['adjusted_probs'][i]:.4f})")


if __name__ == "__main__":
    main()
