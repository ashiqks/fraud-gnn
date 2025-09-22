import argparse
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import NeighborLoader

from fraud_gnn import load_neo4j_csv
from fraud_gnn.models.graphsage import GraphSAGE


def compute_class_weights(y: torch.Tensor) -> torch.Tensor:
    mask = y >= 0
    y_valid = y[mask]
    if y_valid.numel() == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)
    pos = (y_valid == 1).sum().item()
    neg = (y_valid == 0).sum().item()
    if pos == 0 or neg == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)
    # Weight inversely proportional to frequency
    total = pos + neg
    w0 = total / (2.0 * neg)
    w1 = total / (2.0 * pos)
    return torch.tensor([w0, w1], dtype=torch.float32)


def train_epoch(model, loader, optimizer, device, class_weights):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index)
        y = batch.y
        mask = y >= 0
        if mask.sum() == 0:
            continue
        loss = F.cross_entropy(out[mask], y[mask], weight=class_weights.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * int(mask.sum())
    return total_loss / max(1, len(loader.dataset))


@torch.no_grad()
def evaluate(model, data, device) -> Tuple[float, float]:
    model.eval()
    x, edge_index, y = data.x.to(device), data.edge_index.to(device), data.y
    logits = model(x, edge_index).cpu()
    mask = y >= 0
    if mask.sum() == 0:
        return float('nan'), float('nan')
    probs = torch.softmax(logits[mask], dim=1)[:, 1].numpy()
    y_true = y[mask].numpy()
    try:
        auc_pr = average_precision_score(y_true, probs)
    except Exception:
        auc_pr = float('nan')
    try:
        auc_roc = roc_auc_score(y_true, probs)
    except Exception:
        auc_roc = float('nan')
    return float(auc_pr), float(auc_roc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", default="data/transactions_features.csv")
    parser.add_argument("--edges", default="data/edges.csv")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=65536)
    parser.add_argument("--num_neighbors", nargs="*", type=int, default=[10, 10])
    args = parser.parse_args()

    data, node_ids = load_neo4j_csv(args.nodes, args.edges)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphSAGE(
        in_channels=data.num_node_features,
        hidden_channels=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
        out_channels=2,
    ).to(device)

    class_weights = compute_class_weights(data.y)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # Neighbor sampling for scalability
    loader = NeighborLoader(
        data,
        num_neighbors=args.num_neighbors,
        batch_size=args.batch_size,
        shuffle=True,
    )

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, device, class_weights)
        auc_pr, auc_roc = evaluate(model, data, device)
        print(f"epoch={epoch:03d} loss={loss:.4f} aucpr={auc_pr:.4f} auc={auc_roc:.4f}")

    # Save final checkpoint
    torch.save({
        "model_state": model.state_dict(),
        "in_channels": data.num_node_features,
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
    }, "checkpoints/graphsage.pt")


if __name__ == "__main__":
    main()


