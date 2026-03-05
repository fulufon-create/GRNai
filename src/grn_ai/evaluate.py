from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_predictions(pred_edges: pd.DataFrame, gold_edges: pd.DataFrame) -> dict[str, float]:
    """Evaluate predicted scores against labeled edges."""
    merged = gold_edges.merge(pred_edges, on=["regulator", "target"], how="left")
    merged["score"] = merged["score"].fillna(0.0)

    y_true = merged["label"].astype(int)
    y_score = merged["score"].astype(float)

    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "aupr": float(average_precision_score(y_true, y_score)),
    }
