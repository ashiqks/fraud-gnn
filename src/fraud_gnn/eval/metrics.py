from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, k: int = 100) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    try:
        metrics["aucpr"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        metrics["aucpr"] = float("nan")
    try:
        metrics["auc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        metrics["auc"] = float("nan")

    # F1 at default threshold 0.5
    y_pred = (y_prob >= 0.5).astype(int)
    try:
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        metrics["precision"] = float(p)
        metrics["recall"] = float(r)
        metrics["f1"] = float(f1)
    except Exception:
        metrics["precision"] = metrics["recall"] = metrics["f1"] = float("nan")

    # Precision@k (top-k by probability)
    try:
        k_eff = min(k, y_prob.shape[0])
        topk_idx = np.argpartition(-y_prob, k_eff - 1)[:k_eff]
        precision_at_k = float(y_true[topk_idx].mean()) if k_eff > 0 else float("nan")
        metrics[f"precision@{k_eff}"] = precision_at_k
    except Exception:
        metrics[f"precision@{k}"] = float("nan")

    return metrics



