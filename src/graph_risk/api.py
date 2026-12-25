"""FastAPI service for node risk scoring, alternate-supplier recommendations, and metrics."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

from graph_risk.artifacts import DEFAULT_ARTIFACTS_DIR, ServingBundle, load_serving_bundle
from graph_risk.models.recommender import recommend_alternatives


def _risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "critical"
    if prob >= 0.45:
        return "elevated"
    if prob >= 0.25:
        return "moderate"
    return "low"


def create_app(
    bundle: ServingBundle | None = None,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> FastAPI:
    """Create the FastAPI application with an optional pre-loaded ServingBundle."""
    app = FastAPI(
        title="Supply Chain Graph Risk API",
        version="0.1.0",
        description="Cascading disruption risk predictions and GraphSAGE-embedding alternate supplier recommendations.",
    )
    state: dict[str, ServingBundle | None] = {"bundle": bundle}

    def _get_bundle() -> ServingBundle:
        if state["bundle"] is None:
            try:
                state["bundle"] = load_serving_bundle(artifacts_dir)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["bundle"]

    @app.get("/health")
    def health() -> dict[str, object]:
        try:
            b = _get_bundle()
            return {
                "status": "ok",
                "num_nodes": int(len(b.node_df)),
                "primary_model": b.primary_model,
                "available_models": list(b.risk_by_model.keys()),
            }
        except HTTPException:
            return {"status": "degraded", "detail": "Artifacts not yet loaded"}

    @app.get("/nodes/{node_id}/risk")
    def get_node_risk(
        node_id: int,
        model: str | None = Query(default=None, description="Optional model key override"),
    ) -> dict[str, object]:
        b = _get_bundle()
        if node_id < 0 or node_id >= len(b.node_df):
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found")

        model_key = model or b.primary_model
        if model_key not in b.risk_by_model:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model '{model_key}'. Available: {list(b.risk_by_model.keys())}",
            )

        row = b.node_df.iloc[node_id]
        prob = float(b.risk_by_model[model_key][node_id])
        all_scores = {k: round(float(arr[node_id]), 4) for k, arr in b.risk_by_model.items()}
        return {
            "node_id": int(node_id),
            "name": str(row["name"]),
            "tier": int(row["tier"]),
            "tier_label": str(row["tier_label"]),
            "category": str(row["category"]),
            "region": str(row["region"]),
            "model": model_key,
            "risk_probability": round(prob, 4),
            "risk_band": _risk_tier(prob),
            "local_vulnerability": round(float(row["local_vulnerability"]), 4),
            "cascade_1hop": round(float(row["cascade_1hop"]), 4),
            "cascade_2hop": round(float(row["cascade_2hop"]), 4),
            "model_scores": all_scores,
        }

    @app.get("/nodes/{node_id}/alternatives")
    def get_node_alternatives(
        node_id: int,
        top_k: int = Query(default=5, ge=1, le=20),
        max_risk: float = Query(default=0.50, ge=0.05, le=1.0),
        same_tier_only: bool = Query(default=True),
    ) -> dict[str, object]:
        b = _get_bundle()
        if node_id < 0 or node_id >= len(b.node_df):
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found")

        primary_probs = b.risk_by_model[b.primary_model]
        recs = recommend_alternatives(
            node_id=node_id,
            node_df=b.node_df,
            embeddings=b.embeddings,
            predicted_risk=primary_probs,
            top_k=top_k,
            max_risk=max_risk,
            same_tier_only=same_tier_only,
        )
        src = b.node_df.iloc[node_id]
        return {
            "query_node": {
                "node_id": int(node_id),
                "name": str(src["name"]),
                "tier": int(src["tier"]),
                "category": str(src["category"]),
                "region": str(src["region"]),
                "predicted_risk": round(float(primary_probs[node_id]), 4),
            },
            "embedding_model": "pytorch_graphsage",
            "alternatives": recs,
        }

    @app.get("/metrics")
    def get_metrics() -> dict[str, object]:
        b = _get_bundle()
        return b.metrics_payload

    return app


app = create_app()
