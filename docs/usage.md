# Using the decoder

[Overview](../README.md) · [Architecture](model.md) · [Evaluation](results.md)

Start with the [base installation](../README.md#quickstart). The two examples below use only NumPy, pandas and this package. They run independently, and [CI executes both](../tests/test_docs.py).

## Combine answers for a single clip

Suppose a model is confident that someone opened a door and sat down. When asked to list every action, it ranks only *open door* first. The two questions share a recording, so they can inform each other.

Here the `multi` question has 15 possible sets and the `combination` question has four choices. This gives 60 joint assignments. The command-line demo adds a four-way single-action question, bringing the count to 240.

```python
import numpy as np
import pandas as pd

from cuhkx.clip_graph import MULTI_COMBINATIONS
from cuhkx.joint_consistency_clip_graph import JointConsistencyClipGraphReranker

actions = ["open door", "close door", "sit down", "stand up"]
pairs = [
    "open door, sit down",
    "close door, sit down",
    "close door, stand up",
    "stand up, open door",
]
questions = pd.DataFrame(
    [["multi", *actions], ["combination", *pairs]],
    columns=["category", *"ABCD"],
    index=["all_actions", "pair"],
)
questions["path"] = "clip-01"

# Higher scores are better. Index 0 is the set {A}, and pair A means {A, C}.
evidence = {
    "all_actions": {"parent_set_scores": np.array([0.0] + [-3.0] * 14)},
    "pair": {"parent_logits": np.array([6.0, 0.0, -4.0, -4.0])},
}
graph = JointConsistencyClipGraphReranker(questions, evidence)
result = graph.rerank()["all_actions"]
selected = MULTI_COMBINATIONS[result["prediction"]]
assert result["joint_assignments"] == 60
assert selected == (0, 2)
print([actions[i] for i in selected])
```

Expected output is `['open door', 'sit down']`. The graph returns a **candidate index**. For a multi-answer question, index 5 means the sixth set, `AC`. Reading it as a single option would lose the answer.

### Data and score formats

Use a unique question ID as the DataFrame index. Include `path`, `category` and four text columns named `A` through `D`. Key the evidence dictionary by the same IDs. Each row describes one question. The graph does not need an answer column.

| Category | Evidence key | Candidates in order | Adjusted scores |
| --- | --- | --- | --- |
| `single`, `combination`, `emotion`, `object_interaction` | `parent_logits` | Four options, A through D | `adjusted_logits` |
| `multi` | `parent_set_scores` | 15 sets in `MULTI_COMBINATIONS` | `adjusted_set_scores` |
| `sequence` | `parent_perm_scores` | 24 orders in `SEQUENCE_PERMUTATIONS` | `adjusted_perm_scores` |

Supply one-dimensional logits or log probabilities. If starting from probabilities, take their logarithms first. Use `-np.inf` for unavailable candidates and keep at least one finite candidate per question. For a missing multi-answer option, mask every set that contains it. Normalize adjusted scores with softmax when you need probabilities.

### Grouping and safeguards

- **Grouping.** By default, identical paths form one group. Pass `clip_ids` to group different paths for the same recording. Pass `scope_ids` to keep different people or time intervals separate. Both are mappings from question IDs.
- **Action names.** Matching ignores case and repeated whitespace. A comma separates actions in a combination option. For ambiguous punctuation or synonyms, provide `option_atoms` mapping each question ID to four lists of canonical action strings.
- **Sequence questions.** The graph assumes every listed action occurred. If the task allows distractors, pass `sequence_occurrence` with a boolean for every sequence question. A false value disables that question's action-presence evidence. The graph preserves the predicted temporal order.
- **Computation.** The explicit model enumerates assignments for `single`, `multi` and `combination` questions. Fewer than two eligible questions or more than 100,000 assignments trigger the [one-pass fallback](../src/cuhkx/clip_graph.py). Check `joint_applied` and `joint_fallback` before reading `joint_assignments`. The limit is configurable through `JointGraphConfig`.

## Fuse emotion probabilities

This API takes **probabilities** in the question's original A–D order. The three sources must describe the same options. The mask below excludes D before normalization.

```python
import numpy as np

from cuhkx.fususu_sparse_clip_graph import FususuSparseClipGraphV5

result = FususuSparseClipGraphV5().fuse(
    visual=[0.44, 0.36, 0.15, 0.05],
    generic=[0.30, 0.40, 0.20, 0.10],
    imu=[0.08, 0.72, 0.12, 0.08],
    option_mask=[True, True, True, False],
)
assert result["adjusted_probs"][3] == 0
assert np.isclose(result["adjusted_probs"].sum(), 1)
assert "ABCD"[result["prediction"]] == "B"
print("ABCD"[result["prediction"]])
```

The output is `B`. The unmasked [CLI example](../src/cuhkx/demo.py) includes D, so its normalized probabilities differ.

## Connect a PyTorch head

Install the `model` extra and follow [the training example](../examples/train_step.py) for tensor construction. The head consumes precomputed embeddings. Use `model.eval()` and `torch.inference_mode()` for inference. The table assumes the default CTC sequence decoder and a batch of size B.

| Method | Relevant output | Graph input for one question |
| --- | --- | --- |
| `forward_classification` | B × 4 logits with four text queries | `parent_logits` |
| `forward_multi_distribution` | First tuple element, B × 15 log probabilities | `parent_set_scores` |
| `forward_sequence` | B × 64 × 5 window logits including the blank class | Apply `sequence_ctc_permutation_scores` to the batch, then use one 24-element row as `parent_perm_scores` |

For each output tensor, convert row i with `tensor[i].detach().cpu().numpy()`. Keep question IDs aligned with batch rows. The underlying [input shapes and device order](model.md#query-conditioned-retrieval) matter even when a modality is masked.

## Which components require fitted weights?

| Component | Required inputs beyond scores |
| --- | --- |
| Explicit joint graph and v5 probability fusion | None. Both use fixed defaults. |
| [Canonical graph ensemble](../src/cuhkx/canonical_relational_clip_graph.py) | A nonempty list of NPZ files. Each contains `feature_version` equal to `numeric_action_relations_24_v1`, `w1` (32 × 24), `b1` (32,), `w2` (1 × 32) and `b2` (1,). |
| [Window refiner](../src/cuhkx/window_evidence_clip_graph.py) | An NPZ file with `weight` (1 × 31) and `bias` (1,), plus a four-element `parent_probs` vector and 4 × 30 window features per emotion question. |
| [IMU classifiers](../src/cuhkx/imu.py) | Fitted Random Forest and Extra Trees models with semantic emotion labels. `make_estimator` constructs an unfitted model. |
| [Neural decoder](../src/cuhkx/hierarchical_head.py) | Matching input features and trained parameters for meaningful predictions. The training example starts from random weights. |

The tests use temporary synthetic weights to check array layouts and invariants. They cannot measure competition accuracy.
