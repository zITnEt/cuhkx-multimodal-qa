"""Exact inference over related action questions from one recording.

Uses only question semantics and supplied model scores. No fit method, answer
memory, source/subject routing, action-frequency prior, or temporal-order prior.
"""

import math
import re
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from cuhkx.clip_graph import MULTI_COMBINATIONS, ImprovedClipGraphReranker


@dataclass(frozen=True)
class JointGraphConfig:
    # Global settings selected on the development validation cache, not a
    # claim of independently measured transfer to another checkpoint/dataset.
    strength: float = 32.0
    contradiction_penalty: float = 4.0
    max_assignments: int = 100_000


def canonical_action(text):
    """Retain word order and negation; no dataset vocabulary or synonym table."""
    return re.sub(r"\s+", " ", text.strip().casefold())


def _logsumexp(scores):
    maximum = np.max(scores)
    if np.isneginf(maximum):
        return -np.inf
    return maximum + np.log(np.exp(scores - maximum).sum())


class JointConsistencyClipGraphReranker:
    """Joint marginal inference over Single, Multi, and Combination candidates.

    Each evidence entry supplies four parent_logits, fifteen parent_set_scores
    in MULTI_COMBINATIONS order, or 24 parent_perm_scores for Sequence. Multi
    scores already include the model's estimate of the answer count.

    Question IDs index df. Default grouping uses exact paths. clip_ids may map
    IDs to verified recording IDs; scope_ids may additionally separate people or
    time intervals. No dataset path layout is inferred. Combination options are
    interpreted as comma-delimited conjunctions; use option_atoms to override
    this input grammar with four lists of canonical actions per question.

    Sequence semantics: the four listed actions occur and the question asks for
    their order.
    sequence_occurrence may explicitly map Sequence IDs to booleans if another
    task does not guarantee occurrence. Sequence order itself is unchanged.

    Components with fewer than two action questions or too many assignments
    retain the current graph's outputs. Emotion and object-interaction targets
    also retain the current graph. Exact marginal modes need not form a single
    joint MAP assignment: constraints are soft, and uncertainty is marginalized.
    """

    version = "joint_action_consistency_v1"
    action_categories = frozenset({"single", "multi", "combination"})

    def __init__(
        self,
        df,
        evidence,
        *,
        config=None,
        clip_ids=None,
        scope_ids=None,
        option_atoms=None,
        sequence_occurrence=None,
    ):
        self.config = config or JointGraphConfig()
        for value in (self.config.strength, self.config.contradiction_penalty):
            if not np.isfinite(value) or value < 0:
                raise ValueError("Graph settings must be finite and nonnegative")
        if not isinstance(self.config.max_assignments, int) or self.config.max_assignments < 1:
            raise ValueError("max_assignments must be a positive integer")
        if not df.index.is_unique or set(evidence) - set(df.index):
            raise ValueError("Evidence requires unique, known question IDs")
        self.df = df.copy()
        self.evidence = evidence
        self.atoms = {}
        self.sequence_occurrence = sequence_occurrence
        self.components = {}
        for q, ev in evidence.items():
            category = df.at[q, "category"]
            if category not in self.action_categories | {
                "sequence",
                "emotion",
                "object_interaction",
            }:
                raise ValueError(f"Unsupported category: {category}")
            field, width = self._field(category)
            values = np.asarray(ev[field], dtype=float)
            if values.shape != (width,):
                raise ValueError(f"{q}: expected {width} candidate scores")
            ImprovedClipGraphReranker._probabilities(values)
            if category == "sequence" and sequence_occurrence is not None:
                if not isinstance(sequence_occurrence[q], (bool, np.bool_)):
                    raise ValueError("Sequence occurrence flags must be booleans")
            clip = clip_ids[q] if clip_ids is not None else df.at[q, "path"]
            if clip is None or (isinstance(clip, float) and np.isnan(clip)):
                raise ValueError("Missing clip ID")
            key = (clip, scope_ids[q]) if scope_ids is not None else clip
            self.components.setdefault(key, []).append(q)
            # Baseline fallback must use exactly the same caller-defined scope.
            # A local integer key is sufficient and avoids pandas tuple indexing.
            self.df.at[q, "path"] = str(list(self.components).index(key))
            if option_atoms is not None:
                options = option_atoms[q]
                if len(options) != 4 or any(isinstance(a, str) for a in options):
                    raise ValueError("option_atoms requires four lists of action strings")
            else:
                options = []
                for letter in "ABCD":
                    text = df.at[q, letter]
                    text = text if isinstance(text, str) else ""
                    options.append(text.split(",") if category == "combination" else [text])
            self.atoms[q] = tuple(
                frozenset(canonical_action(a) for a in option if isinstance(a, str) and a.strip())
                for option in options
            )
        self.baseline = ImprovedClipGraphReranker(self.df, evidence)
        if sequence_occurrence is not None:
            for q, occurs in sequence_occurrence.items():
                if q in evidence and self.df.at[q, "category"] == "sequence" and not occurs:
                    self.baseline._sources[q] = (np.zeros(4), 0.0)
            self.baseline.supports = {q: self.baseline._support(q) for q in evidence}

    @staticmethod
    def _field(category):
        if category == "multi":
            return "parent_set_scores", 15
        if category == "sequence":
            return "parent_perm_scores", 24
        return "parent_logits", 4

    def rerank(self):
        """Return a result per question ID, preserving the caller's evidence.

        Each prediction indexes the candidates for its question category.
        When joint_applied is true, joint_assignments counts the enumerated
        combinations. Otherwise joint_fallback explains the one-pass result.
        """
        output = self.baseline.rerank()
        for q, result in output.items():
            result.update(
                graph_version=self.version, joint_applied=False, joint_fallback="no_joint_component"
            )
        for questions in self.components.values():
            active = [q for q in questions if self.df.at[q, "category"] in self.action_categories]
            if len(active) < 2:
                continue
            states, unaries, universes = [], [], []
            for q in active:
                category = self.df.at[q, "category"]
                options = self.atoms[q]
                states.append(
                    [frozenset().union(*(options[i] for i in s)) for s in MULTI_COMBINATIONS]
                    if category == "multi"
                    else options
                )
                field, _ = self._field(category)
                values = np.asarray(self.evidence[q][field], dtype=float).copy()
                # Keep unavailable options/candidate masks unavailable.
                valid_options = np.array([bool(a) for a in options])
                available = (
                    np.array([all(valid_options[i] for i in s) for s in MULTI_COMBINATIONS])
                    if category == "multi"
                    else valid_options
                )
                values[~available] = -np.inf
                if not np.isfinite(values).any():
                    raise ValueError(f"{q}: no available candidate with finite score")
                unaries.append(values - values.max())
                universes.append(frozenset().union(*options))
            count = math.prod(len(s) for s in states)
            if count > self.config.max_assignments:
                for q in active:
                    output[q]["joint_fallback"] = "assignment_limit"
                continue
            assignments = np.array(list(product(*(range(len(s)) for s in states))))
            total = np.sum([unaries[i][assignments[:, i]] for i in range(len(active))], axis=0)
            known = frozenset().union(
                *(
                    frozenset().union(*self.atoms[q])
                    for q in questions
                    if self.df.at[q, "category"] == "sequence"
                    and (self.sequence_occurrence is None or self.sequence_occurrence[q])
                )
            )
            structural = np.zeros(count)
            for k, assignment in enumerate(assignments):
                selected = [states[i][candidate] for i, candidate in enumerate(assignment)]
                for i, j in combinations(range(len(active)), 2):
                    a, b = selected[i], selected[j]
                    structural[k] += len(a & b) / max(1, len(a | b))
                    # Only Multi explicitly says which offered actions are absent.
                    # Nonselected single-choice distractors do not assert absence.
                    for target, asserted in ((i, b), (j, a)):
                        if self.df.at[active[target], "category"] == "multi":
                            missing = (asserted & universes[target]) - selected[target]
                            structural[k] -= (
                                self.config.contradiction_penalty
                                * len(missing)
                                / max(1, len(asserted))
                            )
                for i, q in enumerate(active):
                    structural[k] += len(selected[i] & known)
                    if self.df.at[q, "category"] == "multi":
                        structural[k] -= len((known & universes[i]) - selected[i])
            total += self.config.strength * structural
            total -= _logsumexp(total)
            for i, q in enumerate(active):
                scores = np.array(
                    [
                        _logsumexp(total[assignments[:, i] == candidate])
                        for candidate in range(len(states[i]))
                    ]
                )
                field, _ = self._field(self.df.at[q, "category"])
                result = dict(self.evidence[q])
                result[field.replace("parent_", "adjusted_")] = scores
                if self.df.at[q, "category"] != "multi":
                    result["adjusted_probs"] = np.exp(scores)
                result.update(
                    prediction=int(scores.argmax()),
                    graph_version=self.version,
                    graph_strength=self.config.strength,
                    joint_applied=True,
                    joint_fallback=None,
                    joint_assignments=count,
                    joint_questions=len(active),
                    sequence_action_count=len(known),
                )
                output[q] = result
        return output
