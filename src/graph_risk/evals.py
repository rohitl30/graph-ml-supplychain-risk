"""Evaluation metrics, validation threshold tuning, and benchmark export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def tune_f1_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Choose the F1-maximizing probability threshold strictly on the validation split."""
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.15, 0.85, 71):
        preds = (probs_val >= thr).astype(np.int64)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)


def precision_recall_at_k(
    y_true: np.ndarray,
    probs: np.ndarray,
    top_frac: float = 0.10,
) -> tuple[float, float, int]:
    """Compute Precision@K and Recall@K for the top `top_frac` highest-risk nodes."""
    k = max(1, int(np.ceil(len(y_true) * top_frac)))
    top_idx = np.argsort(-probs)[:k]
    hits = int(y_true[top_idx].sum())
    total_pos = int(y_true.sum())
    precision = float(hits / k)
    recall = float(hits / max(total_pos, 1))
    return precision, recall, k


def evaluate_model(
    model_key: str,
    display_name: str,
    y_val: np.ndarray,
    probs_val: np.ndarray,
    y_test: np.ndarray,
    probs_test: np.ndarray,
    multi_hop_test: np.ndarray,
    train_time_s: float,
    inference_latency_ms: float,
    num_features: int,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """Compute all benchmark KPIs on the held-out test set."""
    threshold = tune_f1_threshold(y_val, probs_val)
    preds_test = (probs_test >= threshold).astype(np.int64)

    roc_auc = float(roc_auc_score(y_test, probs_test))
    pr_auc = float(average_precision_score(y_test, probs_test))
    f1 = float(f1_score(y_test, preds_test, zero_division=0))
    prec10, rec10, k10 = precision_recall_at_k(y_test, probs_test, top_frac=0.10)
    brier = float(brier_score_loss(y_test, np.clip(probs_test, 0.0, 1.0)))

    mh_mask = multi_hop_test == 1
    if mh_mask.sum() > 0:
        multi_hop_recall = float(preds_test[mh_mask].mean())
    else:
        multi_hop_recall = 0.0

    record: dict[str, object] = {
        "model": model_key,
        "display_name": display_name,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1": round(f1, 4),
        "decision_threshold": threshold,
        "precision_at_10pct": round(prec10, 4),
        "recall_at_10pct": round(rec10, 4),
        "top_k_nodes": k10,
        "brier_score": round(brier, 4),
        "multi_hop_recall": round(multi_hop_recall, 4),
        "multi_hop_test_count": int(mh_mask.sum()),
        "train_time_s": round(float(train_time_s), 4),
        "inference_latency_ms": round(float(inference_latency_ms), 4),
        "num_features": int(num_features),
    }
    if extra:
        record.update(extra)
    return record


def save_benchmark_outputs(
    results: list[dict[str, object]],
    dataset_stats: dict[str, object],
    gnn_histories: dict[str, dict[str, list[float]]],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Save benchmark results to JSON and summary CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_results.json"
    csv_path = output_dir / "benchmark_summary.csv"

    payload = {
        "dataset": dataset_stats,
        "models": results,
        "gnn_histories": gnn_histories,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    cols = [
        "display_name",
        "roc_auc",
        "pr_auc",
        "f1",
        "precision_at_10pct",
        "recall_at_10pct",
        "brier_score",
        "multi_hop_recall",
        "train_time_s",
        "inference_latency_ms",
    ]
    df = pd.DataFrame(results)[cols]
    df.to_csv(csv_path, index=False)
    return json_path, csv_path
