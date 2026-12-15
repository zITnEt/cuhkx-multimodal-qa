"""Check both probability routes, their gradients and the sequence decoder."""

import pytest

torch = pytest.importorskip("torch")

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.sequence_ctc import sequence_ctc_loss, sequence_ctc_permutation_scores
from cuhkx.stage2_head import _multi_set_log_probabilities


def setup_model():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    model = SharedCategoryMISTHead(
        512,
        6,
        hidden_dimension=16,
        vjepa_dimension=16,
        dropout=0,
    ).eval()
    video = torch.randn(2, 6, 64, 512)
    text = torch.randn(2, 4, 512)
    mask = torch.ones(2, 6, dtype=torch.bool)
    vj = torch.randn(2, 4, 32, 16)
    sets = torch.randn(2, 15, 512)
    return model, video, text, mask, vj, sets


def test_fusion_matches_arithmetic_probabilities_and_routes_gradients():
    model, v, t, mask, vj, sets = setup_model()
    routes = []
    original = model._decode

    def decode(query, streams, weights, category):
        routes.append((category, query.shape[1]))
        return original(query, streams, weights, category)

    model._decode = decode
    log_p, options, counts, combination = model.forward_multi_distribution(
        v,
        t,
        mask,
        multi_text=sets,
        vjepa_video=vj,
    )
    expected = (
        0.3 * combination.softmax(-1) + 0.7 * _multi_set_log_probabilities(options, counts).exp()
    )
    torch.testing.assert_close(log_p.exp(), expected)
    torch.testing.assert_close(log_p.exp().sum(-1), torch.ones(2))
    assert routes == [("multi", 4), ("combination", 15)]
    torch.nn.functional.nll_loss(log_p, torch.tensor([4, 14])).backward()
    for module in (
        model.classification_scorers["combination"],
        model.multi_option_scorer,
        model.multi_cardinality_rho,
        model.category_adapters["combination"],
        model.category_adapters["multi"],
    ):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    for block in model.query_decoder:
        for category in ("multi", "combination"):
            assert block.category_beta.grad[model.categories.index(category)].abs().sum() > 0


def test_ctc_matches_gold_nll_for_all_orders():
    torch.manual_seed(12)
    logits = torch.randn(24, 8, 5)
    scores = sequence_ctc_permutation_scores(logits)
    assert scores.shape == (24, 24)
    torch.testing.assert_close(
        -scores.diagonal().mean(), sequence_ctc_loss(logits, torch.arange(24))
    )
