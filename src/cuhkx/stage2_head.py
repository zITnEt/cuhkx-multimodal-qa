"""Temporal encoder and joint distribution over the 15 nonempty answer sets."""

import torch
from torch import nn

from .clip_graph import MULTI_SUBSET_MASK, MULTI_SUBSET_SIZES

TRAINABLE_CATEGORIES = (
    "single",
    "multi",
    "emotion",
    "combination",
    "object_interaction",
    "sequence",
)


class DilatedTemporalSequenceEncoder(nn.Module):
    """Lightweight sequence-only temporal context at the native window rate."""

    def __init__(self, hidden_dimension: int, *, layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        if layers <= 0:
            raise ValueError("Sequence temporal layers must be positive")
        self.blocks = nn.ModuleList()
        for layer in range(layers):
            dilation = 2**layer
            self.blocks.append(
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(hidden_dimension),
                        "depthwise": nn.Conv1d(
                            hidden_dimension,
                            hidden_dimension,
                            kernel_size=3,
                            padding=dilation,
                            dilation=dilation,
                            groups=hidden_dimension,
                        ),
                        "pointwise": nn.Conv1d(hidden_dimension, hidden_dimension, kernel_size=1),
                        "dropout": nn.Dropout(dropout),
                    }
                )
            )

    def forward(self, timeline: torch.Tensor) -> torch.Tensor:
        if timeline.ndim != 4:
            raise ValueError("Sequence temporal encoder expects [B,C,T,H]")
        batch, candidates, windows, hidden = timeline.shape
        output = timeline
        for block in self.blocks:
            residual = output
            encoded = block["norm"](output).reshape(batch * candidates, windows, hidden)
            encoded = encoded.transpose(1, 2)
            encoded = block["depthwise"](encoded)
            encoded = torch.nn.functional.gelu(encoded)
            encoded = block["pointwise"](encoded).transpose(1, 2)
            encoded = encoded.reshape(batch, candidates, windows, hidden)
            output = residual + block["dropout"](encoded)
        return output


def _multi_set_scores(
    option_logits: torch.Tensor, cardinality_logits: torch.Tensor
) -> torch.Tensor:
    """Unnormalized joint scores in the repository's canonical subset order."""
    if option_logits.ndim != 2 or option_logits.shape[1] != 4:
        raise ValueError("Multi set loss expects option logits [B,4]")
    if cardinality_logits.shape != option_logits.shape:
        raise ValueError("Multi set loss expects cardinality logits [B,4]")
    mask = torch.as_tensor(
        MULTI_SUBSET_MASK, device=option_logits.device, dtype=option_logits.dtype
    )
    sizes = torch.as_tensor(MULTI_SUBSET_SIZES - 1, device=option_logits.device)
    included = torch.nn.functional.logsigmoid(option_logits) @ mask.T
    excluded = torch.nn.functional.logsigmoid(-option_logits) @ (1 - mask).T
    return torch.log_softmax(cardinality_logits, dim=-1)[:, sizes] + included + excluded


def _multi_set_log_probabilities(option_logits, cardinality_logits):
    """All fifteen nonempty sets compete in one global normalization."""
    return torch.log_softmax(_multi_set_scores(option_logits, cardinality_logits), dim=-1)
