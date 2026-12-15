"""Train the two Multi routes for one CPU step using synthetic embeddings."""

import torch
from torch.nn import functional as F

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.schema import MULTI_COMBINATIONS


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = SharedCategoryMISTHead(512, 6, hidden_dimension=16, vjepa_dimension=16, dropout=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Each sample has four individual option queries and 15 full-set queries.
    batch = dict(
        video=torch.randn(2, 6, 64, 512),
        text=torch.randn(2, 4, 512),
        modality_mask=torch.ones(2, 6, dtype=torch.bool),
        multi_text=torch.randn(2, 15, 512),
        vjepa_video=torch.randn(2, 4, 32, 16),
    )
    targets = torch.tensor([MULTI_COMBINATIONS.index(s) for s in [(0, 2), (1, 2, 3)]])
    optimizer.zero_grad()
    log_probs, *_ = model.forward_multi_distribution(**batch)
    loss = F.nll_loss(log_probs, targets)
    loss.backward()
    optimizer.step()
    print(f"One CPU update | {len(targets)} questions | initial set NLL {loss.item():.4f}")


if __name__ == "__main__":
    main()
