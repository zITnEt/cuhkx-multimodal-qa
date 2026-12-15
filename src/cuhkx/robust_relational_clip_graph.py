"""Cross-fittable action graph with numeric relational features and deduplication.

No action names, subject identities, question IDs, or answer labels enter the
learned scorer. Canonical action strings only establish within-clip relations.
The feature schema and trained weights still require transfer validation.
"""

from itertools import combinations, product

import numpy as np

from cuhkx.clip_graph import MULTI_COMBINATIONS
from cuhkx.joint_consistency_clip_graph import JointConsistencyClipGraphReranker

ASSIGNMENTS = np.array(list(product(range(4), range(15), range(4))))
FEATURE_VERSION = "numeric_action_relations_24_v1"


def numeric_features(options, log_scores, known):
    """Single/Multi/Combination options and scores -> shared candidate features.

    Option sets retain negation/order through the parent canonicalizer. The
    feature network sees only probabilities and relation counts/fractions.
    """
    states = [
        options[0],
        [frozenset().union(*(options[1][i] for i in subset)) for subset in MULTI_COMBINATIONS],
        options[2],
    ]
    universes = [frozenset().union(*o) for o in options]
    unaries, context = [], []
    for values in log_scores:
        values = np.asarray(values, dtype=float)
        values = values - values.max()
        unaries.append(values)
        p = np.exp(values)
        p /= p.sum()
        context.extend(
            [
                -np.sum(p * np.log(np.maximum(p, 1e-30))) / np.log(len(p)),
                float(np.sort(p)[-1] - np.sort(p)[-2]),
            ]
        )
    features, valid = [], []
    for indices in ASSIGNMENTS:
        selected = [states[i][a] for i, a in enumerate(indices)]
        positive = known | frozenset().union(*selected)
        negative_multi = universes[1] - selected[1]
        negative_single = universes[0] - selected[0]
        overlap = [
            len(selected[i] & selected[j]) / max(1, len(selected[i] | selected[j]))
            for i, j in combinations(range(3), 2)
        ]
        missing = [
            len((selected[j] & universes[1]) - selected[1]) / max(1, len(selected[j]))
            for j in (0, 2)
        ]
        sequence = sum(len(s & known) for s in selected) - len((known & universes[1]) - selected[1])
        false_combo = sum(
            bool(s) and s <= positive for j, s in enumerate(states[2]) if j != indices[2]
        )
        features.append(
            [max(-80.0, unaries[i][a]) / 16 for i, a in enumerate(indices)]
            + [
                sum(overlap),
                sum(missing),
                sequence / 4,
                len(positive - known) / 4,
                len(positive & negative_multi) / 4,
                len(positive & negative_single) / 4,
                false_combo / 4,
            ]
            + context
            + overlap
            + missing
            + [len(s & known) / max(1, len(s)) for s in selected]
        )
        valid.append(all(np.isfinite(unaries[i][a]) for i, a in enumerate(indices)))
    return np.asarray(features, dtype=np.float32), np.asarray(valid)


class RobustRelationalClipGraphReranker:
    """Learned three-node action scorer; other components use preserved v1.

    weights is a trusted locally generated NPZ, loaded without pickle. Pass the
    appropriate cross-fitted weights for validation. Full-refit weights are for
    new inference only and must never be scored as validation on training rows.
    Accepts v1's clip_ids, scope_ids, option_atoms, and sequence_occurrence inputs.
    Exact duplicate question/evidence nodes are collapsed before any inference.
    Different but correlated predictions are not automatically independent.
    """

    version = "deduplicated_relational_mlp_v2"

    def __init__(self, df, evidence, *, weights, **kwargs):
        with np.load(weights, allow_pickle=False) as archive:
            if str(archive["feature_version"]) != FEATURE_VERSION:
                raise ValueError("Unsupported relational feature contract")
            self.w1, self.b1 = archive["w1"].copy(), archive["b1"].copy()
            self.w2, self.b2 = archive["w2"].copy(), archive["b2"].copy()
        if (
            self.w1.shape != (32, 24)
            or self.b1.shape != (32,)
            or self.w2.shape != (1, 32)
            or self.b2.shape != (1,)
        ):
            raise ValueError("Invalid learned graph weight shapes")
        if not all(np.isfinite(a).all() for a in (self.w1, self.b1, self.w2, self.b2)):
            raise ValueError("Nonfinite learned graph weights")
        initial = JointConsistencyClipGraphReranker(df, evidence, **kwargs)
        self.aliases = {}
        signatures = {}
        for clip, questions in initial.components.items():
            for q in questions:
                category = df.at[q, "category"]
                field, _ = initial._field(category)
                scores = np.asarray(evidence[q][field], dtype=float)
                scores = scores - scores.max()
                question = str(df.at[q, "question"]) if "question" in df else category
                # Order-sensitive duplicate key is intentionally strict. Identical
                # rows duplicated with a new ID cannot create extra evidence.
                signature = (clip, category, question, initial.atoms[q], tuple(scores))
                self.aliases[q] = signatures.setdefault(signature, q)
        unique = {q: evidence[q] for q in evidence if self.aliases[q] == q}
        self.graph = JointConsistencyClipGraphReranker(df.loc[list(unique)], unique, **kwargs)

    def rerank(self):
        out = self.graph.rerank()
        for result in out.values():
            result.update(graph_version=self.version, learned_graph_applied=False)
        for questions in self.graph.components.values():
            active = [
                q
                for q in questions
                if self.graph.df.at[q, "category"] in self.graph.action_categories
            ]
            categories = [self.graph.df.at[q, "category"] for q in active]
            if sorted(categories) != ["combination", "multi", "single"]:
                continue
            active.sort(
                key=lambda q: ["single", "multi", "combination"].index(
                    self.graph.df.at[q, "category"]
                )
            )
            known = frozenset().union(
                *(
                    frozenset().union(*self.graph.atoms[q])
                    for q in questions
                    if self.graph.df.at[q, "category"] == "sequence"
                    and (
                        self.graph.sequence_occurrence is None or self.graph.sequence_occurrence[q]
                    )
                )
            )
            fields = ["parent_logits", "parent_set_scores", "parent_logits"]
            features, valid = numeric_features(
                [self.graph.atoms[q] for q in active],
                [self.graph.evidence[q][field] for q, field in zip(active, fields, strict=True)],
                known,
            )
            hidden = np.tanh(features @ self.w1.T + self.b1)
            scores = (hidden @ self.w2.T + self.b2).reshape(-1)
            scores[~valid] = -np.inf
            if not np.isfinite(scores).any():
                raise ValueError("No finite joint candidates")
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()
            for column, q in enumerate(active):
                marginal = np.bincount(
                    ASSIGNMENTS[:, column],
                    weights=probabilities,
                    minlength=(15 if column == 1 else 4),
                )
                logp = np.full(marginal.shape, -np.inf)
                np.log(marginal, out=logp, where=marginal > 0)
                result = dict(self.graph.evidence[q])
                result[fields[column].replace("parent_", "adjusted_")] = logp
                if column != 1:
                    result["adjusted_probs"] = marginal
                result.update(
                    prediction=int(marginal.argmax()),
                    graph_version=self.version,
                    learned_graph_applied=True,
                )
                out[q] = result
        return {
            q: dict(out[representative], deduplicated_to=representative)
            for q, representative in self.aliases.items()
        }
