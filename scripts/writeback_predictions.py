import argparse
import math
from typing import List

import pandas as pd
import torch
from neo4j import GraphDatabase

from fraud_gnn import load_neo4j_csv
from fraud_gnn.models.graphsage import GraphSAGE


def chunked(iterable, size):
    for i in range(0, len(iterable), size):
        yield iterable[i : i + size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", default="data/transactions_features.csv")
    parser.add_argument("--edges", default="data/edges.csv")
    parser.add_argument("--ckpt", default="checkpoints/graphsage.pt")
    parser.add_argument("--uri", default="neo4j://127.0.0.1:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", required=True)
    parser.add_argument("--batch", type=int, default=2000)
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

    df = pd.DataFrame({"id": node_ids, "fraud_score": probs})

    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    query = (
        "UNWIND $batch as row "
        "MATCH (t:Transaction {tx_id: row.id}) "
        "SET t.fraud_score = toFloat(row.fraud_score)"
    )

    with driver.session() as session:
        for rows in chunked(df.to_dict("records"), args.batch):
            session.execute_write(lambda tx: tx.run(query, batch=rows))

    driver.close()
    print(f"Wrote fraud_score for {len(df)} transactions")


if __name__ == "__main__":
    main()


