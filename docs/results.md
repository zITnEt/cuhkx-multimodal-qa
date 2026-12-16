# Evaluation and provenance

[Overview](../README.md) · [Architecture](model.md) · [Python API](usage.md)

**35th of 213 teams · 78.53% exact-match accuracy** on the [final Kaggle leaderboard](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track/leaderboard).

| Leaderboard | Rank | Kaggle score | Exact-match accuracy |
| --- | ---: | ---: | ---: |
| Private (final) | 35 / 213 | 0.78529 | 78.529% |
| Public | 40 / 213 | 0.79824 | 79.824% |

Kaggle determines the final placement from the private split. On December 16, 2026, I checked the final standings through the Kaggle API and the public standings in the leaderboard export. Both list 213 teams. The README rounds the private accuracy to two decimal places.

The [competition](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track) scores one exact answer per question. Multi-answer predictions must match the entire set. Sequence predictions must match the entire order.

## Kaggle submission audit

The account history contained 51 entries at the time of the audit, including 49 completed submissions. Four uploads tied for the highest private score. Comparing the CSV contents identified two distinct prediction vectors among those four uploads. Both came from the same five-fold model family.

| Variant | Kaggle submission IDs | Public | Private |
| --- | --- | ---: | ---: |
| Canonical graph | 56417065, 56426852 | 0.78947 | 0.78529 |
| v5 emotion fusion | 56259668, 56417085 | 0.79824 | 0.78529 |

The two variants had the same 682 question IDs in the same order. They differed on 46 answers. Public accuracy increased by 0.877 percentage points. An unchanged private score does not tell us whether the two models made the same mistakes. The ranks above come from the team standings. The submission IDs identify individual uploads.

### Source identity

- Original branch: `codex/multi-combination-probability-fusion`
- Recovered base revision: `e8457a504217d4d9cb967745bf8e8bd5e61ef193`
- Experiment: `multi_probability_fusion_parent_trial8_cv5_300e`, trial 08
- Inference: mean of five normalized fold predictions, followed by graph inference

The graph changes were local at submission time. The base commit alone cannot regenerate the submission. The public package extracts the decoder, graph and specialist components from the recovered source and removes machine-specific training and storage code.

### File identity

The hashes below match the historical experiment records and downloaded Kaggle files. Hash the CSV bytes after replacing CRLF with LF. Only submission 56426852 needed line-ending normalization. Both v5 downloads also match the original raw hash.

```text
canonical  34ae0bcb226f8f2fabd9dc2a72663a07333d1a3b53634f22aa35c89870564c4a
v5         8e1c62a26837cd037725667227dcfb15be067502134a84cdc1ac061a68a60a63
```

The hashes identify files, not their scores. Kaggle account records provide the scores. The uploaded predictions remain private.

### What can be verified here?

| Claim | Evidence | Scope |
| --- | --- | --- |
| The public code runs on CPU | [CI workflow](../.github/workflows/tests.yml) and [training example](../examples/train_step.py) | Synthetic data, with randomly initialized neural weights |
| The graph can recover an omitted action | [Worked example](usage.md#combine-answers-for-a-single-clip) and [tests](../tests/test_joint_consistency_clip_graph.py) | A controlled example of the explicit scoring rule |
| The team placed 35th of 213 | [Kaggle leaderboard](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track/leaderboard) | Final private standings, separate from the public ranking |
| The historical submissions reached the reported scores | Kaggle account records, submission IDs and matching file hashes above | Requires access to the original submissions for independent verification |

## Development results

| Out-of-fold comparison | All questions | Emotion subset |
| --- | ---: | ---: |
| v4 window model | 3,222 / 4,087 | 376 / 809 |
| v5 emotion fusion | 3,244 / 4,087 | 398 / 809 |

The emotion subset gained 4, 2, 7, 4 and 5 correct answers across the five folds. Overall accuracy moved from 78.84% to 79.37%. These are historical development measurements. Model selection used the out-of-fold results, so the estimate may be optimistic.

The two comparisons use different baselines. The leaderboard table compares v5 with the canonical graph. The development table compares v5 with the later v4 window model. Recomputing the development figures would require the original fold ledgers, split assignments and feature caches.
