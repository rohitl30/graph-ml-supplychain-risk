"""Risk prediction models and embedding-based alternate supplier recommendation."""

from graph_risk.models.gnn import (
    GCNRiskNet,
    GNNResult,
    GraphSAGERiskNet,
    train_gcn,
    train_graphsage,
)
from graph_risk.models.recommender import recommend_alternatives
from graph_risk.models.tabular import TabularResult, train_tabular_baselines

__all__ = [
    "GNNResult",
    "GCNRiskNet",
    "GraphSAGERiskNet",
    "TabularResult",
    "recommend_alternatives",
    "train_gcn",
    "train_graphsage",
    "train_tabular_baselines",
]
