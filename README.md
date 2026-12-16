# CUHK-X Large Model Track · Multimodal Video QA

**35th of 213 teams · 78.53% exact-match accuracy** on the [final Kaggle leaderboard](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track/leaderboard).

[![Tests](https://github.com/zITnEt/cuhkx-multimodal-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/zITnEt/cuhkx-multimodal-qa/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-306998)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-23775c)](LICENSE)

I built a PyTorch model that combines video, skeleton tracking and wearable motion data to answer multiple-choice questions about which actions occurred and in what order.

## Approach

- **Multimodal attention.** Each answer query attends to ten feature streams from two video encoders (InternVideo2 and V-JEPA 2), skeleton tracking and inertial sensors.
- **Exact answer sets.** The model scores all 15 nonempty subsets of four options. It combines predictions about individual actions and the number of correct answers with scores for complete answer sets.
- **Temporal reasoning.** A connectionist temporal classification (CTC) decoder scores all 24 possible orders of four actions.
- **Clip graph.** The graph scores related questions together. In the example below, the model initially misses *sit down* when asked for every action. Evidence from a second question recovers it.

![Synthetic example showing the graph comparing 240 combinations of three answers and adding sit down to open door.](docs/clip-graph.svg)

[Run the demo](#quickstart) · [Explore the architecture](docs/model.md) · [Use the Python API](docs/usage.md) · [Review the results](docs/results.md)

## Results

I compared two inference methods using the same five-fold ensemble and 682 test questions. Kaggle evaluated the public and private splits separately.

| Inference method | Private accuracy | Public accuracy |
| --- | ---: | ---: |
| Canonical clip graph | 78.529% | 78.947% |
| Canonical graph with emotion fusion | 78.529% | **79.824%** |

The emotion classifier changed 46 answers. Public accuracy rose by 0.877 percentage points, while private accuracy stayed flat. [Submission audit and validation results →](docs/results.md)

## Quickstart

Use Python 3.11 or 3.12 in an isolated environment. The demo runs on CPU with NumPy and pandas. It uses synthetic scores, so you can inspect the graph without downloading any models or recordings.

```bash
git clone https://github.com/zITnEt/cuhkx-multimodal-qa.git
cd cuhkx-multimodal-qa
python -m pip install -e .
cuhkx-demo
```

```text
Which actions occurred? (240 joint assignments)
  Independent answer: open door
  With related questions: open door + sit down
Emotion: visual A -> fused B (probability 0.5514)
```

The [demo](src/cuhkx/demo.py) uses explicit consistency rules. The competition system also learned how to score relationships between answers. The [Python walkthrough](docs/usage.md) shows how to supply your own scores and interpret each prediction.

## Implementation guide

| Challenge | Design choice | Code |
| --- | --- | --- |
| Video and sensors run at different rates | Each answer query attends to ten feature streams on their native timelines. A learned gate combines the evidence. | [Cross-attention](src/cuhkx/hierarchical_head.py) |
| Partial answers receive zero credit | Two scoring routes rank all 15 nonempty subsets of four options. One predicts membership and count, the other reads full set descriptions. | [Set decoder](src/cuhkx/stage2_head.py) |
| Duplicate questions can amplify evidence | Sort options, merge matching questions and scores, then restore the original option order. | [Canonical graph](src/cuhkx/canonical_relational_clip_graph.py) |
| Greedy decoding can omit an action | Sum temporal alignment probabilities for each of the 24 valid orders. | [CTC decoder](src/cuhkx/sequence_ctc.py) |
| Visual emotion cues can be ambiguous | Combine two video estimates with a motion classifier trained on five wearable devices. | [IMU features](src/cuhkx/imu.py) · [Fusion](src/cuhkx/fususu_sparse_clip_graph.py) |

## Train one batch and run the tests

```bash
python -m pip install -e ".[model,imu,dev]"
python examples/train_step.py
python -m pytest -q
```

The [training example](examples/train_step.py) runs one optimizer step on synthetic embeddings. The [tests](tests) check both gradient paths, candidate ordering, missing sensors, duplicate questions and temporal alignment. [Development setup and checks](CONTRIBUTING.md)

**Reproduction scope.** This release includes the decoder, graph inference, sensor features and runnable examples. Reproducing the historical Kaggle scores requires the original recordings, cached embeddings, fold assignments and trained weights. Those files and the test predictions are excluded.

## Credits and license

The spectral emotion specialist draws on Fususu’s *LB 0.77777 Exact Submission Research Handoff* notebook. The model computes its own predictions. The original experiment used frozen InternVideo2 and V-JEPA 2 visual features and LIMU-BERT wearable features. [Apache 2.0](LICENSE) covers the original source code. Competition data and third-party models retain their own terms.
