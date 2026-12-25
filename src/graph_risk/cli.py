"""Command-line interface (`graph-risk`): train, eval, charts, and serve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from graph_risk.artifacts import DEFAULT_ARTIFACTS_DIR, load_serving_bundle, save_serving_bundle
from graph_risk.charts import DEFAULT_CHARTS_DIR, generate_all_charts
from graph_risk.data import generate_supply_chain_graph
from graph_risk.evals import evaluate_model, save_benchmark_outputs
from graph_risk.features import build_graph_enhanced_features
from graph_risk.models.gnn import train_gcn, train_graphsage
from graph_risk.models.tabular import train_tabular_baselines


def run_train_pipeline(
    seed: int = 42,
    results_dir: Path = Path("results"),
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    epochs: int = 240,
) -> dict[str, object]:
    """Generate graph, train all 5 models, evaluate on held-out test set, and save artifacts."""
    dataset = generate_supply_chain_graph(seed=seed)
    x_graph, graph_feature_names = build_graph_enhanced_features(dataset)

    y_val = dataset.labels[dataset.val_mask]
    y_test = dataset.labels[dataset.test_mask]
    mh_test = dataset.multi_hop_driven[dataset.test_mask]

    tabular_results = train_tabular_baselines(
        x_raw=dataset.features,
        raw_feature_names=dataset.feature_names,
        x_graph=x_graph,
        graph_feature_names=graph_feature_names,
        y=dataset.labels,
        train_mask=dataset.train_mask,
        val_mask=dataset.val_mask,
        test_mask=dataset.test_mask,
        seed=seed,
    )
    gcn_res = train_gcn(dataset=dataset, epochs=epochs, seed=seed)
    sage_res = train_graphsage(dataset=dataset, epochs=epochs, seed=seed)

    eval_records: list[dict[str, object]] = []
    risk_by_model: dict[str, object] = {}

    for res in tabular_results:
        rec = evaluate_model(
            model_key=res.name,
            display_name=res.display_name,
            y_val=y_val,
            probs_val=res.val_probs,
            y_test=y_test,
            probs_test=res.test_probs,
            multi_hop_test=mh_test,
            train_time_s=res.train_time_s,
            inference_latency_ms=res.inference_latency_ms,
            num_features=res.num_features,
            extra={"uses_graph": res.uses_graph_features, "model_family": "tabular_or_gbdt"},
        )
        eval_records.append(rec)
        risk_by_model[res.name] = res.all_probs

    for gnn in [gcn_res, sage_res]:
        rec = evaluate_model(
            model_key=gnn.name,
            display_name=gnn.display_name,
            y_val=y_val,
            probs_val=gnn.val_probs,
            y_test=y_test,
            probs_test=gnn.test_probs,
            multi_hop_test=mh_test,
            train_time_s=gnn.train_time_s,
            inference_latency_ms=gnn.inference_latency_ms,
            num_features=int(dataset.features.shape[1]),
            extra={
                "uses_graph": True,
                "model_family": "pytorch_gnn",
                "num_params": gnn.num_params,
                "best_epoch": gnn.best_epoch,
                "best_val_pr_auc": round(gnn.best_val_pr_auc, 4),
            },
        )
        eval_records.append(rec)
        risk_by_model[gnn.name] = gnn.all_probs

    gnn_histories = {
        gcn_res.name: gcn_res.history,
        sage_res.name: sage_res.history,
    }
    stats = dataset.stats()
    json_path, csv_path = save_benchmark_outputs(
        results=eval_records,
        dataset_stats=stats,
        gnn_histories=gnn_histories,
        output_dir=results_dir,
    )
    metrics_payload = {
        "dataset": stats,
        "models": eval_records,
    }
    save_serving_bundle(
        node_df=dataset.node_df,
        embeddings=sage_res.embeddings,
        risk_by_model=risk_by_model,
        primary_model=sage_res.name,
        metrics_payload=metrics_payload,
        artifacts_dir=artifacts_dir,
    )
    return {
        "dataset": dataset,
        "dataset_stats": stats,
        "models": eval_records,
        "primary_risk": sage_res.all_probs,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def _cmd_train(args: argparse.Namespace) -> None:
    out = run_train_pipeline(
        seed=args.seed,
        results_dir=Path(args.results_dir),
        artifacts_dir=Path(args.artifacts_dir),
        epochs=args.epochs,
    )
    print(json.dumps({"dataset": out["dataset_stats"], "models": out["models"]}, indent=2))


def _cmd_eval(args: argparse.Namespace) -> None:
    path = Path(args.results_dir) / "benchmark_results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `graph-risk train` first.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps({"dataset": payload["dataset"], "models": payload["models"]}, indent=2))


def _cmd_charts(args: argparse.Namespace) -> None:
    results_dir = Path(args.results_dir)
    artifacts_dir = Path(args.artifacts_dir)
    charts_dir = Path(args.charts_dir)

    dataset = generate_supply_chain_graph(seed=args.seed)
    bundle = load_serving_bundle(artifacts_dir)
    paths = generate_all_charts(
        dataset=dataset,
        predicted_risk=bundle.risk_by_model[bundle.primary_model],
        benchmark_json_path=results_dir / "benchmark_results.json",
        charts_dir=charts_dir,
    )
    for p in paths:
        print(f"Generated: {p}")


def _cmd_serve(args: argparse.Namespace) -> None:
    uvicorn.run("graph_risk.api:app", host=args.host, port=args.port, reload=args.reload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graph-risk",
        description="Multi-tier supply chain cascading disruption risk CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Generate graph, train all models, and save artifacts.")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--epochs", type=int, default=240)
    p_train.add_argument("--results-dir", type=str, default="results")
    p_train.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Print saved benchmark metrics JSON.")
    p_eval.add_argument("--results-dir", type=str, default="results")
    p_eval.set_defaults(func=_cmd_eval)

    p_charts = sub.add_parser("charts", help="Generate PNG charts into docs/assets/.")
    p_charts.add_argument("--seed", type=int, default=42)
    p_charts.add_argument("--results-dir", type=str, default="results")
    p_charts.add_argument("--artifacts-dir", type=str, default=str(DEFAULT_ARTIFACTS_DIR))
    p_charts.add_argument("--charts-dir", type=str, default=str(DEFAULT_CHARTS_DIR))
    p_charts.set_defaults(func=_cmd_charts)

    p_serve = sub.add_parser("serve", help="Start the FastAPI serving app.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
