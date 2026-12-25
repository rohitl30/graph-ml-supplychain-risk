"""Tests for PyTorch GNNs, recommender, and evaluation utilities."""

from __future__ import annotations

import numpy as np

from graph_risk.data import generate_supply_chain_graph
from graph_risk.evals import evaluate_model, precision_recall_at_k, tune_f1_threshold
from graph_risk.models.gnn import train_gcn, train_graphsage
from graph_risk.models.recommender import recommend_alternatives


def test_gcn_and_graphsage_train_and_produce_normalized_embeddings() -> None:
    ds = generate_supply_chain_graph(seed=42)
    gcn_res = train_gcn(ds, hidden_dim=32, epochs=25, seed=42)
    sage_res = train_graphsage(ds, hidden_dim=32, epochs=25, seed=42)

    for res in [gcn_res, sage_res]:
        assert res.all_probs.shape == (ds.num_nodes,)
        assert np.all((res.all_probs >= 0.0) & (res.all_probs <= 1.0))
        norms = np.linalg.norm(res.embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)
        assert len(res.history["train_loss"]) >= 5


def test_recommender_returns_same_tier_low_risk_backups() -> None:
    ds = generate_supply_chain_graph(seed=42)
    sage_res = train_graphsage(ds, hidden_dim=32, epochs=20, seed=42)
    target_id = int(np.argmax(sage_res.all_probs))
    target_tier = int(ds.node_df.iloc[target_id]["tier"])

    recs = recommend_alternatives(
        node_id=target_id,
        node_df=ds.node_df,
        embeddings=sage_res.embeddings,
        predicted_risk=sage_res.all_probs,
        top_k=5,
        max_risk=0.50,
        same_tier_only=True,
    )
    assert len(recs) == 5
    for rec in recs:
        assert rec["node_id"] != target_id
        assert rec["tier"] == target_tier
        assert -1.0 <= rec["embedding_cosine_sim"] <= 1.0


def test_evaluation_helpers() -> None:
    y = np.array([0, 0, 1, 0, 1, 0, 0, 0, 1, 0])
    probs = np.array([0.1, 0.2, 0.9, 0.15, 0.8, 0.05, 0.3, 0.25, 0.7, 0.12])
    mh = np.array([0, 0, 1, 0, 0, 0, 0, 0, 1, 0])

    thr = tune_f1_threshold(y, probs)
    assert 0.15 <= thr <= 0.85

    prec, rec, k = precision_recall_at_k(y, probs, top_frac=0.20)
    assert k == 2
    assert prec == 1.0
    assert rec == 2.0 / 3.0

    record = evaluate_model(
        model_key="dummy",
        display_name="Dummy",
        y_val=y,
        probs_val=probs,
        y_test=y,
        probs_test=probs,
        multi_hop_test=mh,
        train_time_s=0.1,
        inference_latency_ms=0.2,
        num_features=12,
    )
    assert record["roc_auc"] == 1.0
    assert record["pr_auc"] == 1.0
    assert record["multi_hop_recall"] == 1.0
