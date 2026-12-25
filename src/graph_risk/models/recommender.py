"""Alternate low-risk supplier recommendation over L2-normalized GraphSAGE embeddings."""

from __future__ import annotations

import numpy as np
import pandas as pd


def recommend_alternatives(
    node_id: int,
    node_df: pd.DataFrame,
    embeddings: np.ndarray,
    predicted_risk: np.ndarray,
    top_k: int = 5,
    max_risk: float = 0.50,
    same_tier_only: bool = True,
) -> list[dict[str, object]]:
    """Recommend low-risk backup suppliers using cosine similarity in GraphSAGE embedding space.

    Since GraphSAGE embeddings are L2-normalized, cosine similarity is a dot product.
    Candidates in the same tier with predicted risk <= `max_risk` are ranked by a blend of
    structural/feature similarity and risk reduction bonus.
    """
    if node_id < 0 or node_id >= len(node_df):
        raise ValueError(f"Invalid node_id: {node_id}")

    src_row = node_df.iloc[node_id]
    src_tier = int(src_row["tier"])
    src_cat = str(src_row["category"])
    src_region = str(src_row["region"])
    src_risk = float(predicted_risk[node_id])

    emb = embeddings.astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = np.divide(emb, np.maximum(norms, 1e-8))
    sims = emb_norm @ emb_norm[node_id]

    candidates: list[dict[str, object]] = []
    for cand_id in range(len(node_df)):
        if cand_id == node_id:
            continue
        row = node_df.iloc[cand_id]
        if same_tier_only and int(row["tier"]) != src_tier:
            continue
        cand_risk = float(predicted_risk[cand_id])
        if cand_risk > max_risk:
            continue

        sim = float(sims[cand_id])
        cat_match = 1 if str(row["category"]) == src_cat else 0
        geo_diverse = 1 if str(row["region"]) != src_region else 0
        risk_reduction = max(0.0, src_risk - cand_risk)
        rank_score = 0.55 * sim + 0.25 * risk_reduction + 0.12 * cat_match + 0.08 * geo_diverse

        candidates.append(
            {
                "node_id": int(cand_id),
                "name": str(row["name"]),
                "tier": int(row["tier"]),
                "tier_label": str(row["tier_label"]),
                "category": str(row["category"]),
                "region": str(row["region"]),
                "predicted_risk": round(cand_risk, 4),
                "risk_reduction": round(risk_reduction, 4),
                "embedding_cosine_sim": round(sim, 4),
                "category_match": bool(cat_match),
                "region_diversified": bool(geo_diverse),
                "composite_score": round(float(rank_score), 4),
            }
        )

    # Relax risk threshold gracefully if fewer than top_k candidates matched
    if len(candidates) < top_k and max_risk < 0.99:
        return recommend_alternatives(
            node_id=node_id,
            node_df=node_df,
            embeddings=embeddings,
            predicted_risk=predicted_risk,
            top_k=top_k,
            max_risk=min(1.0, max_risk + 0.25),
            same_tier_only=same_tier_only,
        )

    candidates.sort(key=lambda item: float(item["composite_score"]), reverse=True)
    return candidates[:top_k]
