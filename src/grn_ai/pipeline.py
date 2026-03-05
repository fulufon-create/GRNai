from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_expression, load_gold_standard, load_regulators
from .evaluate import evaluate_predictions
from .models import BaselineGRNConfig, BaselineGRNInferencer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate baseline GRN model.")
    parser.add_argument("--expression", required=True, help="CSV expression matrix path")
    parser.add_argument("--regulators", required=True, help="Text file with regulator genes")
    parser.add_argument("--gold-standard", default=None, help="Optional labeled edges CSV")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--genes-as-rows", action="store_true", help="Transpose expression input")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    expression = load_expression(args.expression, genes_as_rows=args.genes_as_rows)
    regulators = load_regulators(args.regulators)

    config = BaselineGRNConfig(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )
    model = BaselineGRNInferencer(config=config)
    pred_edges = model.fit_predict_edges(expression=expression, regulators=regulators)

    pred_path = output_dir / "predicted_edges.csv"
    pred_edges.to_csv(pred_path, index=False)
    print(f"Saved predictions: {pred_path}")

    if args.gold_standard:
        gold = load_gold_standard(args.gold_standard)
        metrics = evaluate_predictions(pred_edges, gold)
        metrics_path = output_dir / "metrics.txt"
        with open(metrics_path, "w", encoding="utf-8") as f:
            for k, v in metrics.items():
                f.write(f"{k}: {v:.6f}\n")
        print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
