"""Canonical input adapter for the learned graph, with permutation-safe deduplication.

No weights or existing graph code are modified. Sort options by complete semantic
atoms before inference, remap every candidate distribution, and restore original
answer coordinates afterward. This also deduplicates reordered copies of a QA.
"""

from itertools import permutations

import numpy as np

from cuhkx.clip_graph import MULTI_COMBINATIONS
from cuhkx.joint_consistency_clip_graph import canonical_action
from cuhkx.robust_relational_clip_graph import RobustRelationalClipGraphReranker

PERMUTATIONS = tuple(permutations(range(4)))


def candidate_mapping(category, order):
    """New candidate index -> original candidate index."""
    if category == "multi":
        return np.array(
            [
                MULTI_COMBINATIONS.index(tuple(sorted(order[i] for i in subset)))
                for subset in MULTI_COMBINATIONS
            ]
        )
    if category == "sequence":
        return np.array([PERMUTATIONS.index(tuple(order[i] for i in p)) for p in PERMUTATIONS])
    return np.asarray(order)


class CanonicalRelationalClipGraphReranker:
    """Drop-in opt-in adapter; accepts the same arguments as the v2 graph.

    Deduplication identifies complete matching questions, options and scores,
    including option permutations. Paraphrases or different model predictions
    remain distinct. Missing options cannot win even with finite input scores.
    Output evidence belongs to the original row, never the representative copy.
    """

    version = "canonical_relational_v3"

    def __init__(self, df, evidence, *, weights, **kwargs):
        frame = df.copy(deep=True)
        mapped_evidence, atom_mapping = {}, {}
        self.mappings, self.original = {}, evidence
        supplied_atoms = kwargs.get("option_atoms")
        for q, ev in evidence.items():
            category = df.at[q, "category"]
            options = (
                supplied_atoms[q]
                if supplied_atoms is not None
                else [
                    str(df.at[q, letter]).split(",")
                    if category == "combination"
                    else [df.at[q, letter]]
                    for letter in "ABCD"
                ]
            )
            atoms = [
                tuple(
                    sorted(
                        {canonical_action(a) for a in option if isinstance(a, str) and a.strip()}
                    )
                )
                for option in options
            ]
            order = sorted(range(4), key=lambda i: (not bool(atoms[i]), atoms[i]))
            mapping = candidate_mapping(category, order)
            self.mappings[q] = mapping
            atom_mapping[q] = [list(atoms[i]) for i in order]
            for new, old in enumerate(order):
                frame.at[q, "ABCD"[new]] = df.at[q, "ABCD"[old]]
            if "question" in frame:
                frame.at[q, "question"] = canonical_action(str(df.at[q, "question"]))
            field = (
                "parent_set_scores"
                if category == "multi"
                else "parent_perm_scores"
                if category == "sequence"
                else "parent_logits"
            )
            values = np.asarray(ev[field], dtype=float)[mapping].copy()
            available = np.array([bool(atoms[i]) for i in order])
            if category == "multi":
                mask = np.array([all(available[i] for i in s) for s in MULTI_COMBINATIONS])
            elif category == "sequence":
                if not available.all():
                    raise ValueError("Sequence requires four available actions")
                mask = np.ones(24, bool)
            else:
                mask = available
            values[~mask] = -np.inf
            if not np.isfinite(values).any():
                raise ValueError("No finite available candidates")
            item = dict(ev)
            item[field] = values
            for key in (
                "parent_probs",
                "parent_calibrated_opt",
                "parent_opt_logits",
                "parent_option_logits",
            ):
                if key in item:
                    item[key] = np.asarray(item[key])[order].copy()
            mapped_evidence[q] = item
        kwargs["option_atoms"] = atom_mapping
        self.graph = RobustRelationalClipGraphReranker(
            frame, mapped_evidence, weights=weights, **kwargs
        )

    def rerank(self):
        results = self.graph.rerank()
        restored = {}
        for q, result in results.items():
            mapping = self.mappings[q]
            item = dict(self.original[q])
            for key, value in result.items():
                if key.startswith("parent_"):
                    continue
                if key in (
                    "adjusted_logits",
                    "adjusted_probs",
                    "adjusted_set_scores",
                    "adjusted_perm_scores",
                ):
                    v = np.empty_like(value)
                    v[mapping] = value
                    item[key] = v
                else:
                    item[key] = value
            item["prediction"] = int(mapping[result["prediction"]])
            item["graph_version"] = self.version
            restored[q] = item
        return restored


class CanonicalEnsembleClipGraphReranker:
    """Equal-weight probability average; no question-specific model selection."""

    version = "canonical_equal_probability_ensemble_v3"

    def __init__(self, df, evidence, *, weights, **kwargs):
        if isinstance(weights, (str, bytes)) or not weights:
            raise ValueError("Pass a nonempty sequence of weight files")
        self.df = df
        self.graphs = [
            CanonicalRelationalClipGraphReranker(df, evidence, weights=p, **kwargs) for p in weights
        ]

    def rerank(self):
        outputs = [g.rerank() for g in self.graphs]
        result = {}
        for q, first in outputs[0].items():
            category = self.df.at[q, "category"]
            field = (
                "adjusted_set_scores"
                if category == "multi"
                else "adjusted_perm_scores"
                if category == "sequence"
                else "adjusted_logits"
            )
            distributions = []
            for out in outputs:
                scores = np.asarray(out[q][field], float)
                p = np.exp(scores - scores.max())
                distributions.append(p / p.sum())
            p = np.mean(distributions, axis=0)
            logp = np.full(p.shape, -np.inf)
            np.log(p, out=logp, where=p > 0)
            item = dict(first)
            item[field] = logp
            if category not in ("multi", "sequence"):
                item["adjusted_probs"] = p
            item.update(
                prediction=int(p.argmax()),
                graph_version=self.version,
                graph_ensemble_size=len(outputs),
            )
            result[q] = item
        return result
