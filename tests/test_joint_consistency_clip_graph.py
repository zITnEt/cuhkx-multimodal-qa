import copy

import numpy as np
import pandas as pd
import pytest

from cuhkx.clip_graph import MULTI_COMBINATIONS, ImprovedClipGraphReranker
from cuhkx.joint_consistency_clip_graph import JointConsistencyClipGraphReranker as Graph
from cuhkx.joint_consistency_clip_graph import JointGraphConfig


def inputs():
    rows = [
        ("single", "single", ["open door", "close door", "sit down", "stand up"]),
        ("multi", "multi", ["open door", "close door", "sit down", "stand up"]),
        (
            "combo",
            "combination",
            [
                "open door, sit down",
                "close door, sit down",
                "close door, stand up",
                "stand up, open door",
            ],
        ),
    ]
    df = pd.DataFrame(
        [
            dict(qa_id=q, path="new/recording", category=c, **dict(zip("ABCD", opts)))
            for q, c, opts in rows
        ]
    ).set_index("qa_id")
    ev = {
        "single": {"parent_logits": np.array([3.0, 0.0, -4.0, -4.0])},
        "multi": {"parent_set_scores": np.full(15, -3.0)},
        "combo": {"parent_logits": np.array([6.0, 0.0, -4.0, -4.0])},
    }
    ev["multi"]["parent_set_scores"][0] = 0.0
    return df, ev


def test_joint_repairs_incomplete_multi_using_combination():
    df, ev = inputs()
    out = Graph(df, ev).rerank()
    assert out["single"]["prediction"] == 0
    assert out["combo"]["prediction"] == 0
    assert MULTI_COMBINATIONS[out["multi"]["prediction"]] == (0, 2)
    assert np.isclose(np.exp(out["multi"]["adjusted_set_scores"]).sum(), 1)


def test_zero_strength_recovers_raw_and_inputs_unchanged():
    df, ev = inputs()
    original_df, original_ev = df.copy(deep=True), copy.deepcopy(ev)
    out = Graph(df, ev, config=JointGraphConfig(strength=0)).rerank()
    for q, fields in ev.items():
        key = next(iter(fields))
        assert out[q]["prediction"] == int(fields[key].argmax())
        np.testing.assert_array_equal(fields[key], original_ev[q][key])
    pd.testing.assert_frame_equal(df, original_df)


def test_unseen_vocabulary_ids_and_labels_do_not_change_results():
    df, ev = inputs()
    baseline = Graph(df, ev).rerank()
    df["answer"] = "D"
    df["source"] = "unseen dataset"
    df["path"] = "unseen subject/unseen recording"
    for letter in "ABCD":
        for old, new in [
            ("open door", "invented action one"),
            ("close door", "invented action two"),
            ("sit down", "invented action three"),
            ("stand up", "invented action four"),
        ]:
            df[letter] = df[letter].str.replace(old, new, regex=False)
    mapping = {q: "unseen " + q for q in ev}
    df = df.rename(index=mapping)
    ev = {mapping[q]: fields for q, fields in ev.items()}
    out = Graph(df, ev).rerank()
    for q in baseline:
        assert out[mapping[q]]["prediction"] == baseline[q]["prediction"]


def test_question_and_single_option_order_invariance():
    df, ev = inputs()
    old = Graph(df, ev).rerank()
    permutation = [2, 0, 3, 1]
    df.loc["single", list("ABCD")] = df.loc["single", list("ABCD")].to_numpy()[permutation]
    ev["single"]["parent_logits"] = ev["single"]["parent_logits"][permutation]
    result = Graph(df.iloc[::-1], dict(reversed(list(ev.items())))).rerank()
    assert permutation[result["single"]["prediction"]] == old["single"]["prediction"]
    for q in ("combo", "multi"):
        assert result[q]["prediction"] == old[q]["prediction"]


def test_multi_option_permutation_equivariance():
    df, ev = inputs()
    old = Graph(df, ev).rerank()["multi"]
    permutation = [2, 0, 3, 1]
    df.loc["multi", list("ABCD")] = df.loc["multi", list("ABCD")].to_numpy()[permutation]
    indices = [
        MULTI_COMBINATIONS.index(tuple(sorted(permutation[i] for i in s)))
        for s in MULTI_COMBINATIONS
    ]
    ev["multi"]["parent_set_scores"] = ev["multi"]["parent_set_scores"][indices]
    result = Graph(df, ev).rerank()["multi"]
    np.testing.assert_allclose(result["adjusted_set_scores"], old["adjusted_set_scores"][indices])


def test_final_set_distribution_is_the_only_multi_unary():
    df, ev = inputs()
    old = Graph(df, ev).rerank()
    ev["multi"]["parent_calibrated_opt"] = np.full(4, 1e6)
    ev["multi"]["parent_card_logits"] = np.full(4, -1e6)
    new = Graph(df, ev).rerank()
    np.testing.assert_array_equal(
        old["multi"]["adjusted_set_scores"], new["multi"]["adjusted_set_scores"]
    )


def test_candidate_masks_survive_joint_inference():
    df, ev = inputs()
    ev["multi"]["parent_set_scores"][5] = -np.inf
    out = Graph(df, ev).rerank()
    assert np.isneginf(out["multi"]["adjusted_set_scores"][5])
    assert out["multi"]["prediction"] != 5


def test_clip_scope_and_assignment_limit_fallback():
    df, ev = inputs()
    old = ImprovedClipGraphReranker(df, ev).rerank()
    limited = Graph(df, ev, config=JointGraphConfig(max_assignments=1)).rerank()
    for q in old:
        assert limited[q]["prediction"] == old[q]["prediction"]
        assert limited[q]["joint_fallback"] == "assignment_limit"
    separate = Graph(df, ev, scope_ids={q: q for q in ev}).rerank()
    assert all(not r["joint_applied"] for r in separate.values())
    for q in ev:
        assert separate[q]["prediction"] == next(iter(ev[q].values())).argmax()


def test_explicit_clip_ids_and_atoms():
    df, ev = inputs()
    baseline = Graph(df, ev).rerank()
    atoms = {q: [df.at[q, letter].split(",") for letter in "ABCD"] for q in ev}
    for q in ev:
        df.at[q, "path"] = q + "/modality"
    for letter in "ABCD":
        df[letter] = "opaque display text"
    result = Graph(df, ev, clip_ids={q: "recording" for q in ev}, option_atoms=atoms).rerank()
    assert all(result[q]["prediction"] == baseline[q]["prediction"] for q in ev)


def test_sequence_presence_can_be_disabled_and_order_never_changes():
    df, ev = inputs()
    without = Graph(df, ev).rerank()
    df.loc["sequence"] = dict(
        path="new/recording",
        category="sequence",
        A="close door",
        B="stand up",
        C="new action",
        D="another action",
    )
    ev["sequence"] = {"parent_perm_scores": np.arange(24.0)}
    disabled = Graph(df, ev, sequence_occurrence={"sequence": False}).rerank()
    for q in without:
        assert disabled[q]["prediction"] == without[q]["prediction"]
    enabled = Graph(df, ev).rerank()
    assert enabled["single"]["prediction"] != without["single"]["prediction"]
    assert enabled["sequence"]["prediction"] == 23
    assert disabled["sequence"]["prediction"] == 23


@pytest.mark.parametrize(
    "config",
    [
        JointGraphConfig(strength=-1),
        JointGraphConfig(strength=np.nan),
        JointGraphConfig(contradiction_penalty=np.inf),
        JointGraphConfig(max_assignments=0),
    ],
)
def test_invalid_config(config):
    df, ev = inputs()
    with pytest.raises(ValueError):
        Graph(df, ev, config=config)


def test_invalid_ids_and_scores():
    df, ev = inputs()
    with pytest.raises(ValueError):
        Graph(pd.concat([df, df]), ev)
    ev["multi"]["parent_set_scores"][:] = -np.inf
    with pytest.raises(ValueError):
        Graph(df, ev)
