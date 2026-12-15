"""Optional CPU window-evidence refinement of a preserved graph's Emotion outputs."""

import numpy as np

FEATURE_VERSION = "relative_window_cosines_4modalities_5stats_v1"


def window_relative_features(video, text, option_mask=None):
    """Four sensor window embeddings and candidate text -> 30 shared numeric features.

    Sensors must be in Depth, Depth_Color, IR, Thermal order, matching the frozen
    feature cache. No category names, option identities or labels enter the scorer.
    The caller supplies aligned video/text embeddings from the same frozen model.
    """
    video = np.asarray(video, dtype=np.float32)
    text = np.asarray(text, dtype=np.float32)
    if video.ndim != 3 or video.shape[0] != 4 or text.shape != (4, video.shape[-1]):
        raise ValueError("Expected video [4, windows, dim] and text [4, dim]")
    if not np.isfinite(video).all() or not np.isfinite(text).all():
        raise ValueError("Nonfinite embeddings")
    mask = np.ones(4, bool) if option_mask is None else np.asarray(option_mask, dtype=bool)
    if mask.shape != (4,) or not mask.any():
        raise ValueError("At least one available option is required")
    norms = np.linalg.norm(video, axis=-1, keepdims=True)
    video = video / np.maximum(norms, 1e-12)
    text = text / np.maximum(np.linalg.norm(text, axis=-1, keepdims=True), 1e-12)
    similarities = np.einsum("mtd,od->mto", video, text)
    stats = []
    for modality, scores in enumerate(similarities):
        scores = scores[norms[modality, :, 0] > 0]
        if not len(scores):
            stats.append(np.zeros((4, 5)))
            continue
        scores = scores - scores[:, mask].mean(1, keepdims=True)
        stats.append(
            np.stack(
                [
                    scores.mean(0),
                    scores.max(0),
                    np.quantile(scores, 0.75, axis=0),
                    scores.std(0),
                    np.sort(scores, axis=0)[-max(1, len(scores) // 4) :].mean(0),
                ],
                axis=-1,
            )
        )
    stats = np.asarray(stats)
    output = (
        np.concatenate(
            [
                stats.transpose(1, 0, 2).reshape(4, -1),
                stats.mean(0),
                stats.max(0),
            ],
            axis=-1,
        )
        * 10
    )
    output[~mask] = 0
    return output.astype(np.float32)


class WindowEvidenceClipGraphRefiner:
    """Explicit opt-in postprocessor; omitted rows keep their base graph outputs.

    Pass v3 results plus per-Emotion [4,30] window_relative_features. Fold weights
    are for validation; full-refit weights are for unseen inference only.
    """

    version = "window_evidence_linear_v4"

    def __init__(self, *, weights):
        with np.load(weights, allow_pickle=False) as data:
            self.weight = np.asarray(data["weight"], dtype=float)
            self.bias = np.asarray(data["bias"], dtype=float)
        if self.weight.shape != (1, 31) or self.bias.shape != (1,):
            raise ValueError("Invalid window scorer weights")
        if not np.isfinite(self.weight).all() or not np.isfinite(self.bias).all():
            raise ValueError("Nonfinite window scorer weights")

    def rerank(self, df, base_results, window_features):
        output = {q: dict(value) for q, value in base_results.items()}
        for q, features in window_features.items():
            if q not in output or df.at[q, "category"] != "emotion":
                raise ValueError("Window evidence must belong to an available Emotion row")
            item = output[q]
            features = np.asarray(features, dtype=np.float32)
            if features.shape != (4, 30) or not np.isfinite(features).all():
                raise ValueError("Invalid window evidence features")
            mask = np.array(
                [isinstance(df.at[q, key], str) and bool(df.at[q, key].strip()) for key in "ABCD"]
            )
            if not mask.any():
                raise ValueError("No available options")
            p = np.asarray(item["parent_probs"], dtype=float)
            if p.shape != (4,) or not np.isfinite(p).all() or (p < 0).any() or p[mask].sum() <= 0:
                raise ValueError("Invalid parent probabilities")
            logp = np.log(np.maximum(p, 1e-30))
            logp -= logp[mask].mean()
            x = np.concatenate([logp[:, None] / 16, features], axis=-1).astype(np.float32)
            scores = (x @ self.weight.T + self.bias).reshape(-1) + 4 * x[:, 0]
            scores[~mask] = -np.inf
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()
            item.update(
                adjusted_logits=scores,
                adjusted_probs=probabilities,
                prediction=int(probabilities.argmax()),
                graph_version=self.version,
            )
        return output
