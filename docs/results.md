# Evaluation and provenance

The [competition](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track) scores one exact answer per question. Multi-answer predictions must match the entire set. Sequence predictions must match the entire order.

## Kaggle submission audit

The account history contains 51 entries, including 49 completed submissions. Four uploads tied for the highest private score. Comparing the CSV contents identified two distinct prediction vectors. Both came from the same five-fold model family.

| Variant | Kaggle submission IDs | Public | Private |
| --- | --- | ---: | ---: |
| Canonical graph | 56417065, 56426852 | 0.78947 | 0.78529 |
| v5 emotion fusion | 56259668, 56417085 | 0.79824 | 0.78529 |

The v5 variant also achieved the highest public score in the account history. These are submission scores. No final competition rank is claimed.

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

## Development results

| Out-of-fold comparison | All questions | Emotion subset |
| --- | ---: | ---: |
| v4 window model | 3,222 / 4,087 | 376 / 809 |
| v5 emotion fusion | 3,244 / 4,087 | 398 / 809 |

The emotion subset gained 4, 2, 7, 4 and 5 correct answers across the five folds. Overall accuracy moved from 78.84% to 79.37%. These are historical development measurements. Model selection used the out-of-fold results, so the estimate may be optimistic.

The two comparisons use different baselines. The leaderboard table compares v5 with the canonical graph. The development table compares v5 with the later v4 window model. Recomputing the development figures would require the original fold ledgers, split assignments and feature caches.
