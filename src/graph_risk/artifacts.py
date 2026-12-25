"""Save and load trained graph risk artifacts for instant API serving."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ARTIFACTS_DIR = Path("results/artifacts")


@dataclass
class ServingBundle:
    """Precomputed predictions, embeddings, metadata, and metrics loaded by FastAPI."""

    node_df: pd.DataFrame
    embeddings: np.ndarray
    risk_by_model: dict[str, np.ndarray]
    primary_model: str
    metrics_payload: dict[str, object]


def save_serving_bundle(
    node_df: pd.DataFrame,
    embeddings: np.ndarray,
    risk_by_model: dict[str, np.ndarray],
    primary_model: str,
    metrics_payload: dict[str, object],
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> Path:
    """Persist lightweight serving artifacts (CSV + NPZ + JSON)."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    node_df.to_csv(artifacts_dir / "nodes.csv", index=False)
    np.savez_compressed(
        artifacts_dir / "arrays.npz",
        embeddings=embeddings.astype(np.float32),
        **{f"risk_{k}": v.astype(np.float32) for k, v in risk_by_model.items()},
    )
    meta = {
        "primary_model": primary_model,
        "risk_models": list(risk_by_model.keys()),
        "metrics": metrics_payload,
    }
    (artifacts_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return artifacts_dir


def load_serving_bundle(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> ServingBundle:
    """Load persisted serving artifacts from disk."""
    nodes_path = artifacts_dir / "nodes.csv"
    arrays_path = artifacts_dir / "arrays.npz"
    meta_path = artifacts_dir / "metadata.json"

    if not (nodes_path.exists() and arrays_path.exists() and meta_path.exists()):
        raise FileNotFoundError(
            f"Serving artifacts missing in {artifacts_dir}. Run `graph-risk train` first."
        )

    node_df = pd.read_csv(nodes_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    npz = np.load(arrays_path)

    embeddings = npz["embeddings"]
    risk_by_model = {k: npz[f"risk_{k}"] for k in meta["risk_models"]}
    return ServingBundle(
        node_df=node_df,
        embeddings=embeddings,
        risk_by_model=risk_by_model,
        primary_model=str(meta["primary_model"]),
        metrics_payload=dict(meta["metrics"]),
    )
