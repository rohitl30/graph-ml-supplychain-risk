"""Tabular baselines (LogisticRegression, LightGBM) and Graph-Enhanced LightGBM."""

from __future__ import annotations

import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class TabularResult:
    """Predictions, timings, and fitted model for a tabular baseline."""

    name: str
    display_name: str
    model: object
    val_probs: np.ndarray
    test_probs: np.ndarray
    all_probs: np.ndarray
    train_time_s: float
    inference_latency_ms: float
    num_features: int
    feature_names: list[str]
    uses_graph_features: bool


def _measure_inference_ms(predict_fn: callable, x: np.ndarray, repeats: int = 20) -> float:
    # Warm-up
    _ = predict_fn(x)
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = predict_fn(x)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    return float(elapsed_ms)


def train_tabular_baselines(
    x_raw: np.ndarray,
    raw_feature_names: list[str],
    x_graph: np.ndarray,
    graph_feature_names: list[str],
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    seed: int = 42,
) -> list[TabularResult]:
    """Train LogisticRegression, LightGBM (tabular), and LightGBM + Graph Features."""
    results: list[TabularResult] = []
    pos_weight = float((y[train_mask] == 0).sum() / max((y[train_mask] == 1).sum(), 1))

    # 1. LogisticRegression (tabular node features only)
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.6, class_weight="balanced", max_iter=1000, random_state=seed
                ),
            ),
        ]
    )
    t0 = time.perf_counter()
    logreg.fit(x_raw[train_mask], y[train_mask])
    train_s = time.perf_counter() - t0
    lat_ms = _measure_inference_ms(lambda arr: logreg.predict_proba(arr)[:, 1], x_raw)
    all_probs = logreg.predict_proba(x_raw)[:, 1].astype(np.float32)
    results.append(
        TabularResult(
            name="logreg_tabular",
            display_name="LogReg (Tabular)",
            model=logreg,
            val_probs=all_probs[val_mask],
            test_probs=all_probs[test_mask],
            all_probs=all_probs,
            train_time_s=float(train_s),
            inference_latency_ms=lat_ms,
            num_features=int(x_raw.shape[1]),
            feature_names=list(raw_feature_names),
            uses_graph_features=False,
        )
    )

    # 2. LightGBM (tabular node features only)
    lgb_tab = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=15,
        max_depth=4,
        min_child_samples=12,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.3,
        reg_lambda=1.5,
        scale_pos_weight=pos_weight,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    t0 = time.perf_counter()
    lgb_tab.fit(
        x_raw[train_mask],
        y[train_mask],
        eval_set=[(x_raw[val_mask], y[val_mask])],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    train_s = time.perf_counter() - t0
    lat_ms = _measure_inference_ms(lambda arr: lgb_tab.predict_proba(arr)[:, 1], x_raw)
    all_probs = lgb_tab.predict_proba(x_raw)[:, 1].astype(np.float32)
    results.append(
        TabularResult(
            name="lgbm_tabular",
            display_name="LightGBM (Tabular)",
            model=lgb_tab,
            val_probs=all_probs[val_mask],
            test_probs=all_probs[test_mask],
            all_probs=all_probs,
            train_time_s=float(train_s),
            inference_latency_ms=lat_ms,
            num_features=int(x_raw.shape[1]),
            feature_names=list(raw_feature_names),
            uses_graph_features=False,
        )
    )

    # 3. LightGBM + Handcrafted Graph Features (label-free 1-hop + centrality)
    lgb_graph = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.035,
        num_leaves=19,
        max_depth=5,
        min_child_samples=12,
        subsample=0.85,
        colsample_bytree=0.80,
        reg_alpha=0.3,
        reg_lambda=1.5,
        scale_pos_weight=pos_weight,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    t0 = time.perf_counter()
    lgb_graph.fit(
        x_graph[train_mask],
        y[train_mask],
        eval_set=[(x_graph[val_mask], y[val_mask])],
        callbacks=[lgb.early_stopping(45, verbose=False)],
    )
    train_s = time.perf_counter() - t0
    lat_ms = _measure_inference_ms(lambda arr: lgb_graph.predict_proba(arr)[:, 1], x_graph)
    all_probs = lgb_graph.predict_proba(x_graph)[:, 1].astype(np.float32)
    results.append(
        TabularResult(
            name="lgbm_graph_feat",
            display_name="LightGBM + Graph Feat",
            model=lgb_graph,
            val_probs=all_probs[val_mask],
            test_probs=all_probs[test_mask],
            all_probs=all_probs,
            train_time_s=float(train_s),
            inference_latency_ms=lat_ms,
            num_features=int(x_graph.shape[1]),
            feature_names=list(graph_feature_names),
            uses_graph_features=True,
        )
    )

    return results
