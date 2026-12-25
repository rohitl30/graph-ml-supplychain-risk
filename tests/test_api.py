"""Tests for FastAPI endpoints using an in-memory ServingBundle."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from graph_risk.api import create_app
from graph_risk.artifacts import ServingBundle
from graph_risk.data import generate_supply_chain_graph


def _make_client() -> TestClient:
    ds = generate_supply_chain_graph(seed=42)
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(ds.num_nodes, 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    probs = ds.risk_scores_true.astype(np.float32)
    bundle = ServingBundle(
        node_df=ds.node_df,
        embeddings=emb,
        risk_by_model={"pytorch_graphsage": probs, "lgbm_graph_feat": probs * 0.95},
        primary_model="pytorch_graphsage",
        metrics_payload={"dataset": ds.stats(), "models": []},
    )
    return TestClient(create_app(bundle=bundle))


def test_health_and_metrics_endpoints() -> None:
    client = _make_client()
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["num_nodes"] == 600

    m = client.get("/metrics")
    assert m.status_code == 200
    assert m.json()["dataset"]["num_nodes"] == 600


def test_node_risk_and_alternatives_endpoints() -> None:
    client = _make_client()
    r = client.get("/nodes/0/risk")
    assert r.status_code == 200
    data = r.json()
    assert data["node_id"] == 0
    assert 0.0 <= data["risk_probability"] <= 1.0
    assert "pytorch_graphsage" in data["model_scores"]

    alt = client.get("/nodes/0/alternatives?top_k=4")
    assert alt.status_code == 200
    alt_data = alt.json()
    assert len(alt_data["alternatives"]) == 4

    missing = client.get("/nodes/9999/risk")
    assert missing.status_code == 404
