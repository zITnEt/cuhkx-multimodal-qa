# From recordings to exact answers

[Overview](../README.md) · [Python API](usage.md) · [Evaluation](results.md)

The original system had two stages. A neural decoder scored answers independently for each question. A second stage combined evidence across questions about the same recording or, for emotion, across different estimates of the same answer.

```mermaid
flowchart TD
    V["Four camera modalities × two visual encoders"] --> H["Query-conditioned decoder"]
    Q["Question and candidate text"] --> H
    S["Skeleton and wearable embeddings"] --> H
    H --> P["Average probabilities across five folds"]
    P --> A["Action questions"]
    P --> T["Temporal order"]
    P --> E["Emotion questions"]
    A --> G["Canonical graph and joint scoring"]
    T --> O["24 possible orders"]
    T -.->|Action presence| G
    E --> W["Two window refiners"]
    I["Wearable time series"] --> R["Spectral features and tree classifiers"]
    W --> F["Weighted probability fusion"]
    R --> F
```

The diagram shows the main inference paths. Object-interaction questions use the [one-pass graph](../src/cuhkx/clip_graph.py). The public package starts at the embedding or score level. The historical experiment used external feature encoders.

## Query-conditioned retrieval

The decoder receives frozen features. Each of four camera modalities (depth, colorized depth, infrared and thermal) has one InternVideo2 timeline and one V-JEPA 2 timeline. The other two streams represent wearable motion and skeletons. The [decoder block](../src/cuhkx/hierarchical_head.py) uses four sets of attention parameters across ten independent retrievals. It combines each pair of visual outputs before fusing the resulting six modalities.

The [CPU training example](../examples/train_step.py) reduces the hidden size and V-JEPA feature dimension. Its random tensors illustrate the input contract and gradient path.

| Input | Example shape | Meaning |
| --- | --- | --- |
| video | B × 6 × 64 × 512 | Four visual streams and two sensor streams |
| vjepa_video | B × 4 × 32 × 16 | Four additional timelines, reduced feature width |
| text | B × 4 × 512 | One query per candidate |
| multi_text | B × 15 × 512 | One independently encoded query per answer set |
| modality_mask | B × 6 | Availability flags |

Here B is the number of questions. The first four slots of `video` are depth, colorized depth, infrared and thermal. The last two are wearable motion and skeleton features. Each V-JEPA stream uses the mask of its matching camera. A true mask entry indicates availability, and each row needs at least one available modality. Zero visual windows receive no attention. The default V-JEPA width is 1,024. Set `vjepa_dimension` to the actual embedding width.

The wearable slot holds **packed features**. For each of five devices, it contains 72 embedding values, 12 auxiliary measurements and 12 availability flags. Ten device-quality values follow those 480 entries. The [sensor projection](../src/cuhkx/sensor_fusion.py) reads the first 490 values of the 512-wide slot. [The schema](../src/cuhkx/schema.py) defines the field order.

## Two routes to an answer set

A question with four choices has fifteen nonempty subsets. Both routes use the order
`A B C D AB AC AD BC BD CD ABC ABD ACD BCD ABCD`.

1. The membership head estimates each option's inclusion. A second head estimates the number of correct options. The [joint scorer](../src/cuhkx/stage2_head.py) multiplies the probability of the set size by the likelihood of including every selected option and excluding every other option, then normalizes over all sets.
2. The combination head reads full descriptions of the sets. A softmax over its 15 scores gives a second probability distribution.

The training objective is the negative log probability of the correct set under a mixture of 70% membership-and-count and 30% full-description scores. The implementation uses `torch.logaddexp` for numerical stability. [The test](../tests/test_neural.py) checks the mixture against ordinary probability arithmetic and verifies that both routes receive gradients.

## Inference across questions

For a clip with one single-answer, one multi-answer and one combination question, there are 4 × 15 × 4 = **240** assignments. The [explicit model](../src/cuhkx/joint_consistency_clip_graph.py) rewards action agreement. It penalizes omissions when a multi-answer question should list every action. An unselected single-answer distractor alone does not prove absence.

The [learned graph](../src/cuhkx/robust_relational_clip_graph.py) maps 24 numeric features per assignment to one score using a 32-unit hidden layer. It uses overlap, omissions and model confidences. It sums the resulting joint probabilities over the other two questions to get a marginal distribution per question. Taking each marginal's best answer optimizes per-question decisions and may differ from selecting one highest-probability joint assignment.

The [canonical adapter](../src/cuhkx/canonical_relational_clip_graph.py) sorts actions, remaps candidates and restores the original indices after inference. This prevents reordered duplicates from counting as independent evidence. The two trained graph estimators are averaged in probability space. The tests generate small deterministic weights for structural checks.

The learned scorer applies when the active questions, after deduplication, contain exactly one single-action, one multi-answer and one combination question. Other groupings keep the explicit graph's output. The explicit graph can fall back to one-pass scoring when enumeration is too large. See [grouping and safeguards](usage.md#grouping-and-safeguards).

## Temporal order

The default sequence head emits one score per candidate action plus a blank at each of 64 windows. Connectionist temporal classification (CTC) allows repeated frames and gaps. A greedy path can miss an action entirely. The [sequence decoder](../src/cuhkx/sequence_ctc.py) instead evaluates every permutation of the four actions, summing the likelihoods of all alignments compatible with each order. A softmax over those 24 log scores yields a distribution conditional on a valid order.

The action graph can use the presence of the four listed actions as evidence for other questions. It leaves the temporal prediction unchanged. This assumption only makes sense if all four actions actually occur.

## Emotion evidence

The [window refiner](../src/cuhkx/window_evidence_clip_graph.py) compares text and video in each valid window, centers similarities across available options, and turns them into 30 features per answer. Two variants use different text prompts.

The [IMU pipeline](../src/cuhkx/imu.py) uses nine signals per device. Each contributes 24 statistics including spectral entropy, frequency-band power and autocorrelation. Four correlation summaries per device and five availability flags bring the total to 1,105 features. Random Forest and Extra Trees learn semantic emotion classes. Their probabilities are mapped back into the row's option order and averaged.

The [v5 decoder](../src/cuhkx/fususu_sparse_clip_graph.py) takes a weighted sum of log probabilities, masks missing options and applies softmax. The weights are 0.425 for visual windows, 0.129375 for generic prompts and 0.445625 for IMU evidence. This stage only changes emotion answers.

### Wearable recording format

`extract_imu_features((key, unit))` reads CSV files under `unit/IMU/` in filename order. The extractor reads a header row followed by time, device ID and 16 numeric fields. It groups devices by the prefixes `WTC`, `WTLA`, `WTRA`, `WTLL` and `WTRL`. The spectral calculations assume 10 Hz and use row order. Sort and resample irregular recordings before extraction.

A missing device contributes zeros and a presence flag of zero. If every file is missing or has fewer than 18 columns, the result is an all-zero vector. Check the final five flags before treating a vector as measured motion. This 1,105-element vector feeds the tree classifiers separately from the neural decoder's 512-wide wearable slot.
