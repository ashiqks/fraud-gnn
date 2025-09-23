import argparse
import torch
import torch.nn.functional as F
import numpy as np

from fraud_gnn import load_neo4j_csv
from fraud_gnn.models.graphsage import GraphSAGE
from fraud_gnn.eval.metrics import compute_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", default="data/transactions_features.csv")
    parser.add_argument("--edges", default="data/edges.csv")
    parser.add_argument("--ckpt", default="checkpoints/graphsage.pt")
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()

    data, node_ids = load_neo4j_csv(args.nodes, args.edges)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = GraphSAGE(
        in_channels=ckpt["in_channels"],
        hidden_channels=ckpt["hidden"],
        num_layers=ckpt["layers"],
        dropout=ckpt["dropout"],
        out_channels=2,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    model.eval()
    with torch.no_grad():
        logits = model(data.x.to(device), data.edge_index.to(device)).cpu()
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()

    mask = data.y >= 0
    y_true = data.y[mask].numpy()
    y_prob = probs[mask.numpy()]

    m = compute_metrics(y_true, y_prob, k=args.k)
    for k, v in m.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()



