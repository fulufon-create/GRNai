from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


@dataclass
class BaselineGRNConfig:
    n_estimators: int = 200
    random_state: int = 42
    max_depth: int | None = None


class BaselineGRNInferencer:
    """Infer regulator -> target edge scores via per-target tree ensembles."""

    def __init__(self, config: BaselineGRNConfig | None = None):
        self.config = config or BaselineGRNConfig()

    def fit_predict_edges(self, expression: pd.DataFrame, regulators: list[str]) -> pd.DataFrame:
        genes = list(expression.columns)
        valid_regulators = [g for g in regulators if g in genes]
        if not valid_regulators:
            raise ValueError("No regulators overlap with expression matrix columns.")

        x = expression[valid_regulators].to_numpy(dtype=float)
        edges: list[tuple[str, str, float]] = []

        for target in genes:
            if target in valid_regulators:
                candidate_regs = [r for r in valid_regulators if r != target]
            else:
                candidate_regs = valid_regulators

            if not candidate_regs:
                continue

            x_t = expression[candidate_regs].to_numpy(dtype=float)
            y_t = expression[target].to_numpy(dtype=float)

            model = RandomForestRegressor(
                n_estimators=self.config.n_estimators,
                random_state=self.config.random_state,
                max_depth=self.config.max_depth,
                n_jobs=-1,
            )
            model.fit(x_t, y_t)

            importance = np.asarray(model.feature_importances_)
            for reg, score in zip(candidate_regs, importance):
                edges.append((reg, target, float(score)))

        edge_df = pd.DataFrame(edges, columns=["regulator", "target", "score"])
        edge_df = edge_df.sort_values("score", ascending=False).reset_index(drop=True)
        return edge_df
