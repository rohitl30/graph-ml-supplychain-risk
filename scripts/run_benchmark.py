"""Run the full supply chain risk benchmark pipeline: train -> eval -> charts."""

from __future__ import annotations

from pathlib import Path

from graph_risk.charts import generate_all_charts
from graph_risk.cli import run_train_pipeline


def main() -> None:
    out = run_train_pipeline(
        seed=42,
        results_dir=Path("results"),
        artifacts_dir=Path("results/artifacts"),
        epochs=240,
    )
    paths = generate_all_charts(
        dataset=out["dataset"],
        predicted_risk=out["primary_risk"],
        benchmark_json_path=Path("results/benchmark_results.json"),
        charts_dir=Path("docs/assets"),
    )
    print("=== Dataset Stats ===")
    print(out["dataset_stats"])
    print("\n=== Benchmark Models ===")
    for row in out["models"]:
        print(
            f"{row['display_name']:28s} | ROC-AUC={row['roc_auc']:.4f} "
            f"| PR-AUC={row['pr_auc']:.4f} | F1={row['f1']:.4f} "
            f"| R@10%={row['recall_at_10pct']:.4f} | Brier={row['brier_score']:.4f} "
            f"| MH-Rec={row['multi_hop_recall']:.4f} | Train={row['train_time_s']:.2f}s "
            f"| Inf={row['inference_latency_ms']:.2f}ms"
        )
    print("\n=== Charts ===")
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
