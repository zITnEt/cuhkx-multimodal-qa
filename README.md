# CUHK-X · Multimodal video question answering

[![Tests](https://github.com/zITnEt/cuhkx-multimodal-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/zITnEt/cuhkx-multimodal-qa/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-306998)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache%202.0-23775c)](LICENSE)

**78.529% private accuracy · 79.824% public accuracy** on the [CUHK-X Large Model Track](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track). These are my best recorded submission scores across 682 test questions. [Verification and limitations](docs/results.md)

A video shows someone opening a door and sitting down. One model answer says *open door*. Another says *open door and sit down*. Both can be right. But if the first question asks for **every** action, the model has missed one.

I built a PyTorch decoder that combines video, skeleton and wearable features, then uses related questions about the same recording to resolve disagreements. This repository contains the core model and inference code, a CPU demo, and tests using synthetic data.

## Try it locally

With Python 3.11 or 3.12 in a fresh environment, run these commands from the repository root.

```bash
python -m pip install -e .
cuhkx-demo
```

```text
Which actions occurred? (240 joint assignments)
  Independent answer: open door
  With related questions: open door + sit down
Emotion: visual A -> fused B (probability 0.5514)
```

[Change the example scores](src/cuhkx/demo.py) to explore how the predictions move. The demo uses synthetic evidence and the explicit consistency rules. It needs no model download, API key or GPU.

## How the model works

```mermaid
flowchart LR
    V["4 camera streams<br/>2 visual encoders"] --> D["Query-conditioned<br/>cross-attention"]
    S["Skeleton + IMU"] --> D
    Q["Question and<br/>answer text"] --> D
    D --> H["Answer scores"]
    H --> A["Action graph<br/>across questions"]
    H --> T["Temporal order<br/>24 permutations"]
    H --> E["Emotion fusion"]
    I["Spectral IMU features"] --> E
```

| Engineering problem | Approach | Implementation |
| --- | --- | --- |
| Sensors have different timelines | Attend to ten streams at their native resolutions, then learn how to combine them | [Hierarchical decoder](src/cuhkx/hierarchical_head.py) |
| A multi-answer question gets zero credit for a partially correct set | Score all 15 nonempty sets using both individual actions and complete descriptions | [Set scoring](src/cuhkx/stage2_head.py) · [Gradient test](tests/test_neural.py) |
| The same question can appear with shuffled options | Normalize action order, merge equivalent evidence and map the answer back to the original letters | [Canonical graph](src/cuhkx/canonical_relational_clip_graph.py) |
| A greedy temporal decoder can omit an action | Sum alignment probabilities for each of the 24 valid orders using CTC | [Sequence decoder](src/cuhkx/sequence_ctc.py) |
| Visual emotion cues are ambiguous | Combine two window-based estimates with spectral features from five wearable devices | [Signal processing](src/cuhkx/imu.py) · [Fusion](src/cuhkx/fususu_sparse_clip_graph.py) |

## What changed on the leaderboard?

| Pipeline | Public | Private |
| --- | ---: | ---: |
| Canonical action graph | 78.947% | 78.529% |
| Same model with v5 emotion fusion | **79.824%** | **78.529%** |

The two files differ on **46 of 682 answers**. Adding motion evidence improved the public score by 0.877 percentage points. The private score stayed flat. I kept both results because the distinction matters when evaluating the extra complexity of a specialist model.

## Run the model and tests

```bash
python -m pip install -e ".[model,imu,dev]"
python examples/train_step.py
python -m pytest -q
```

The [training example](examples/train_step.py) runs a forward pass, computes the exact-set loss and updates both scoring routes on the CPU. The tests cover permutation invariance, duplicate questions, missing options, gradient flow, CTC scores and wearable feature extraction.

**Reproduction scope.** This is a component release. The historical Kaggle scores come from the original five-fold experiment. The licensed recordings, cached embeddings, trained weights and private test predictions are excluded. [Model details](docs/model.md) · [Submission hashes and evaluation protocol](docs/results.md)

## Credits

The spectral emotion specialist draws on Fususu’s *LB 0.77777 Exact Submission Research Handoff* notebook. The model computes its own predictions. The original experiment used frozen InternVideo2 and V-JEPA 2 visual features and LIMU-BERT wearable features. [Apache 2.0](LICENSE) covers the original source code. Competition data and third-party models retain their own terms.
