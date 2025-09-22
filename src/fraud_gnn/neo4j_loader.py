import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def _parse_embedding_series(
    series: pd.Series,
    expected_dim: Optional[int] = None,
) -> np.ndarray:
    """
    Parse a pandas Series of JSON/list-like embeddings into a 2D numpy array.

    Accepts strings like "[0.1, 0.2]" (from apoc.convert.toJson) or nulls.
    If expected_dim is provided, nulls will become zeros of that size.
    Otherwise, infer the dimension from the first non-null row.
    """
    inferred_dim: Optional[int] = None
    if expected_dim is None:
        for val in series:
            if pd.notna(val):
                try:
                    vec = json.loads(val) if isinstance(val, str) else val
                    inferred_dim = len(vec)
                    break
                except Exception:
                    pass
    dim = expected_dim or inferred_dim or 0

    def parse_cell(cell):
        if pd.isna(cell):
            return np.zeros(dim, dtype=np.float32) if dim > 0 else np.array([], dtype=np.float32)
        try:
            vec = json.loads(cell) if isinstance(cell, str) else cell
            arr = np.asarray(vec, dtype=np.float32)
            if dim and arr.size != dim:
                if arr.size < dim:
                    pad = np.zeros(dim - arr.size, dtype=np.float32)
                    arr = np.concatenate([arr, pad])
                else:
                    arr = arr[:dim]
            return arr
        except Exception:
            try:
                txt = str(cell).strip().strip("[]")
                if not txt:
                    return np.zeros(dim, dtype=np.float32) if dim > 0 else np.array([], dtype=np.float32)
                arr = np.fromstring(txt, sep=",").astype(np.float32)
                if dim and arr.size != dim:
                    if arr.size < dim:
                        pad = np.zeros(dim - arr.size, dtype=np.float32)
                        arr = np.concatenate([arr, pad])
                    else:
                        arr = arr[:dim]
                return arr
            except Exception:
                return np.zeros(dim, dtype=np.float32) if dim > 0 else np.array([], dtype=np.float32)

    parsed = series.apply(parse_cell)
    if len(parsed) == 0:
        return np.empty((0, dim), dtype=np.float32)
    stacked = np.vstack(parsed.values)
    return stacked.astype(np.float32, copy=False)


def load_neo4j_csv(
    node_csv: str = "data/transactions_features.csv",
    edge_csv: str = "data/edges.csv",
) -> Tuple[Data, List[str]]:
    """
    Load exported Neo4j CSVs into a torch_geometric Data object.

    Expects node CSV columns: id, label, time_step, pagerank, community, embedding
    Expects edge CSV columns: src, dst

    Returns (data, node_ids) where node_ids[idx] is the original external id
    of node index idx. This is useful later for write-back.
    """
    df_nodes = pd.read_csv(node_csv)
    df_edges = pd.read_csv(edge_csv)

    for col in ["id", "pagerank", "community", "embedding"]:
        if col not in df_nodes.columns:
            raise ValueError(f"Missing column '{col}' in node CSV: {node_csv}")
    for col in ["src", "dst"]:
        if col not in df_edges.columns:
            raise ValueError(f"Missing column '{col}' in edge CSV: {edge_csv}")

    node_ids: List[str] = df_nodes["id"].astype(str).tolist()
    id_to_idx: Dict[str, int] = {nid: i for i, nid in enumerate(node_ids)}

    pagerank = torch.tensor(df_nodes["pagerank"].fillna(0).values, dtype=torch.float32).unsqueeze(1)

    community = df_nodes["community"].where(df_nodes["community"].notna(), other=-1).astype(int)
    community_t = torch.tensor(community.values, dtype=torch.int64).unsqueeze(1)

    embeddings_np = _parse_embedding_series(df_nodes["embedding"])  # (N, D)
    embeddings = torch.from_numpy(embeddings_np)

    x = pagerank if embeddings.numel() == 0 else torch.cat([pagerank, embeddings], dim=1)

    if "label" in df_nodes.columns:
        labels = df_nodes["label"].where(df_nodes["label"].notna(), other=-1).astype(int)
        y = torch.tensor(labels.values, dtype=torch.int64)
    else:
        y = torch.full((len(df_nodes),), -1, dtype=torch.int64)

    src_idx = df_edges["src"].astype(str).map(id_to_idx)
    dst_idx = df_edges["dst"].astype(str).map(id_to_idx)
    mask = src_idx.notna() & dst_idx.notna()
    src = torch.tensor(src_idx[mask].astype(int).values, dtype=torch.long)
    dst = torch.tensor(dst_idx[mask].astype(int).values, dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.community = community_t
    data.node_ids = node_ids
    return data, node_ids


