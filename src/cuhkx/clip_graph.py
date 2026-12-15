import re
from collections import defaultdict
from itertools import combinations, permutations

import numpy as np
import pandas as pd

MULTI_COMBINATIONS = tuple(
    subset for size in range(1, 5) for subset in combinations(range(4), size)
)
MULTI_SUBSET_SIZES = np.array([len(subset) for subset in MULTI_COMBINATIONS])
MULTI_SUBSET_MASK = np.zeros((15, 4), dtype=bool)
for i, subset in enumerate(MULTI_COMBINATIONS):
    for j in subset:
        MULTI_SUBSET_MASK[i, j] = True

SEQUENCE_PERMUTATIONS = tuple(permutations(range(4)))

# Project default selected on historical parent OOF predictions; transfer to new
# checkpoints is not a measured accuracy guarantee. Explicit strengths override it.
DEFAULT_CLIP_GRAPH_STRENGTHS = {
    "single": 128.0,
    "combination": 128.0,
    "multi": 16.0,
    "object_interaction": 32.0,
    "emotion": 0.0,
    "sequence": 0.0,
}


def extract_words(text):
    if not isinstance(text, str):
        return set()
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    words = set(text.split())
    stopwords = {
        "is",
        "the",
        "a",
        "an",
        "in",
        "on",
        "of",
        "to",
        "and",
        "this",
        "video",
        "action",
        "performed",
        "what",
        "which",
        "how",
        "happens",
        "after",
        "before",
        "during",
        "person",
    }
    return words - stopwords


def jaccard_similarity(words1, words2):
    if not words1 or not words2:
        return 0.0
    return len(words1 & words2) / len(words1 | words2)


class _ClipIndex:
    def __init__(self, df: pd.DataFrame, evidence: dict):
        self.df = df
        self.evidence = evidence

        self.clip_groups = defaultdict(list)
        for qa_id, row in df.iterrows():
            if qa_id in evidence:
                self.clip_groups[row["path"]].append(qa_id)

    def _option_text(self, qa_id, opt_idx):
        return self.df.at[qa_id, "ABCD"[opt_idx]]


class ImprovedClipGraphReranker(_ClipIndex):
    """One-pass, confidence-weighted graph with cardinality-neutral support."""

    version = "centered_marginal_mean_v1"

    @staticmethod
    def _probabilities(scores):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.ndim != 1 or np.isnan(scores).any() or np.isposinf(scores).any():
            raise ValueError("Expected a vector of finite or masked log scores")
        maximum = scores.max()
        if not np.isfinite(maximum):
            raise ValueError("At least one candidate must have a finite score")
        values = np.exp(scores - maximum)
        return values / values.sum()

    def __init__(self, df, evidence):
        super().__init__(df, evidence)
        if not df.index.is_unique or set(evidence) - set(df.index):
            raise ValueError("Graph evidence requires unique, known question IDs")
        self._words = {
            q: [extract_words(self._option_text(q, i)) for i in range(4)] for q in evidence
        }
        self._sources = {}
        for q, ev in evidence.items():
            category = df.at[q, "category"]
            if category == "multi":
                p = self._probabilities(ev["parent_set_scores"])
                membership = p @ MULTI_SUBSET_MASK
            elif category == "sequence":
                membership = np.array([bool(words) for words in self._words[q]], dtype=float)
                self._sources[q] = (membership, 1.0)
                continue
            else:
                p = self._probabilities(ev["parent_logits"])
                membership = p
            positive = p[p > 0]
            entropy = -np.sum(positive * np.log(positive))
            confidence = max(0.0, 1.0 - entropy / np.log(len(p)))
            self._sources[q] = (membership, confidence)
        self.supports = {q: self._support(q) for q in evidence}

    def _support(self, qa_id):
        support = np.zeros(4, dtype=np.float64)
        neighbors = 0
        for source in self.clip_groups[self.df.at[qa_id, "path"]]:
            if source == qa_id:
                continue
            similarities = np.array(
                [
                    [jaccard_similarity(a, b) for b in self._words[source]]
                    for a in self._words[qa_id]
                ]
            )
            if not similarities.any():
                continue
            membership, confidence = self._sources[source]
            support += confidence * (similarities @ membership)
            neighbors += 1
        if neighbors:
            support /= neighbors
        available = np.array(
            [
                isinstance(self.df.at[qa_id, letter], str)
                and bool(self.df.at[qa_id, letter].strip())
                for letter in "ABCD"
            ]
        )
        if available.any():
            support[available] -= support[available].mean()
        support[~available] = 0
        return support

    def rerank(self, lam=None):
        """Accept a scalar strength or a category-to-strength mapping."""
        if lam is None:
            lam = DEFAULT_CLIP_GRAPH_STRENGTHS
        adjusted = {}
        for q, ev in self.evidence.items():
            category = self.df.at[q, "category"]
            strength = float(lam.get(category, 0.0) if isinstance(lam, dict) else lam)
            if not np.isfinite(strength) or strength < 0:
                raise ValueError("Graph strengths must be finite and nonnegative")
            support = self.supports[q]
            result = dict(ev)
            if category == "multi":
                scores = np.asarray(ev["parent_set_scores"], dtype=np.float64).copy()
                scores += strength * (MULTI_SUBSET_MASK @ support)
                result["adjusted_set_scores"] = scores
            elif category == "sequence":
                scores = np.asarray(ev["parent_perm_scores"], dtype=np.float64).copy()
                result["adjusted_perm_scores"] = scores
            else:
                scores = np.asarray(ev["parent_logits"], dtype=np.float64).copy()
                scores += strength * support
                result["adjusted_logits"] = scores
                result["adjusted_probs"] = self._probabilities(scores)
            result["prediction"] = int(scores.argmax())
            result["graph_support"] = support.copy()
            result["graph_strength"] = strength
            adjusted[q] = result
        return adjusted


# Existing branch callers now use the improved graph; comparisons opt into legacy.
ClipGraphReranker = ImprovedClipGraphReranker
