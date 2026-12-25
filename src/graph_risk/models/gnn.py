"""Pure-PyTorch 2-layer GCN and GraphSAGE models for supply chain disruption risk."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from graph_risk.data import SupplyChainDataset


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class GNNResult:
    """Outputs, embeddings, and training history for a PyTorch GNN model."""

    name: str
    display_name: str
    model: nn.Module
    val_probs: np.ndarray
    test_probs: np.ndarray
    all_probs: np.ndarray
    embeddings: np.ndarray
    history: dict[str, list[float]]
    best_epoch: int
    best_val_pr_auc: float
    train_time_s: float
    inference_latency_ms: float
    num_params: int
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray


def build_propagation_matrices(
    dataset: SupplyChainDataset,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Build directed upstream-weighted adjacency and neighbor lists for message passing.

    Supply disruption propagates upstream -> downstream (src -> dst), so a downstream
    node aggregates from its incoming upstream suppliers (row = dst, col = src).
    We also include a small self-weight and weak reverse signal for hub contention.
    """
    n = dataset.num_nodes
    a_up = np.zeros((n, n), dtype=np.float32)
    a_down = np.zeros((n, n), dtype=np.float32)
    neighbors: list[list[int]] = [[] for _ in range(n)]

    for src, dst, attrs in dataset.graph.edges(data=True):
        vol = float(attrs.get("volume_share", 1.0))
        ss = float(attrs.get("single_source", 0.0))
        tr = float(attrs.get("transit_risk", 0.2))
        weight = vol * (1.0 + 0.45 * ss + 0.25 * tr)
        a_up[dst, src] += weight
        a_down[src, dst] += 0.20 * (1.0 + 0.2 * ss)
        neighbors[dst].append(int(src))

    # Row-normalize upstream propagation
    up_sum = a_up.sum(axis=1, keepdims=True)
    a_up_norm = np.divide(a_up, np.maximum(up_sum, 1e-6))

    # Mild reverse (downstream demand/contention) normalization
    down_sum = a_down.sum(axis=1, keepdims=True)
    a_down_norm = np.divide(a_down, np.maximum(down_sum, 1e-6))

    # Combined GCN adjacency with self-loops (weighted so upstream dominates)
    a_gcn = 0.72 * a_up_norm + 0.10 * a_down_norm + 0.45 * np.eye(n, dtype=np.float32)
    gcn_sum = a_gcn.sum(axis=1, keepdims=True)
    a_gcn = np.divide(a_gcn, np.maximum(gcn_sum, 1e-6)).astype(np.float32)

    return a_gcn, a_up_norm.astype(np.float32), neighbors


def _max_pool_neighbors(
    h: torch.Tensor,
    neighbor_indices: list[torch.Tensor],
) -> torch.Tensor:
    """Compute elementwise max pooling over incoming upstream neighbors per node."""
    n, d = h.shape
    out = torch.zeros((n, d), dtype=h.dtype, device=h.device)
    for i, idx in enumerate(neighbor_indices):
        if idx.numel() > 0:
            out[i] = h[idx].max(dim=0).values
    return out


class GCNRiskNet(nn.Module):
    """2-layer Graph Convolutional Network with residual skip connection and LayerNorm."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.conv1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.skip = nn.Linear(in_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.dropout = nn.Dropout(dropout)

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h0 = F.relu(self.input_proj(x))
        h1 = self.norm1(F.relu(self.conv1(adj @ h0)))
        h1 = self.dropout(h1) + h0
        h2 = self.norm2(F.relu(self.conv2(adj @ h1)))
        h2 = self.dropout(h2) + h1
        return F.normalize(h2, p=2, dim=-1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        emb = self.encode(x, adj)
        raw_ctx = F.relu(self.skip(x))
        logits = self.head(torch.cat([emb, raw_ctx], dim=-1)).squeeze(-1)
        return logits


class GraphSAGERiskNet(nn.Module):
    """2-layer GraphSAGE with mean + max neighbor pooling and L2-normalized embeddings."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.sage1 = nn.Linear(in_dim * 3, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.sage2 = nn.Linear(hidden_dim * 3, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.skip = nn.Linear(in_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.dropout = nn.Dropout(dropout)

    def encode(
        self,
        x: torch.Tensor,
        adj_up: torch.Tensor,
        neighbor_indices: list[torch.Tensor],
    ) -> torch.Tensor:
        # Layer 1: [self || upstream_mean || upstream_max]
        mean1 = adj_up @ x
        max1 = _max_pool_neighbors(x, neighbor_indices)
        h1 = self.norm1(F.relu(self.sage1(torch.cat([x, mean1, max1], dim=-1))))
        h1 = self.dropout(h1)

        # Layer 2: 2-hop cascading aggregation [h1 || upstream_mean(h1) || upstream_max(h1)]
        mean2 = adj_up @ h1
        max2 = _max_pool_neighbors(h1, neighbor_indices)
        h2 = self.norm2(F.relu(self.sage2(torch.cat([h1, mean2, max2], dim=-1))))
        h2 = self.dropout(h2) + h1

        return F.normalize(h2, p=2, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        adj_up: torch.Tensor,
        neighbor_indices: list[torch.Tensor],
    ) -> torch.Tensor:
        emb = self.encode(x, adj_up, neighbor_indices)
        raw_ctx = F.relu(self.skip(x))
        logits = self.head(torch.cat([emb, raw_ctx], dim=-1)).squeeze(-1)
        return logits


def _fit_scaler(x: np.ndarray, train_mask: np.ndarray) -> tuple[StandardScaler, np.ndarray]:
    scaler = StandardScaler()
    scaler.fit(x[train_mask])
    x_scaled = scaler.transform(x).astype(np.float32)
    return scaler, x_scaled


def _train_gnn_loop(
    name: str,
    display_name: str,
    model: nn.Module,
    forward_fn: callable,
    encode_fn: callable,
    y_np: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    scaler: StandardScaler,
    epochs: int = 240,
    lr: float = 4e-3,
    weight_decay: float = 1e-3,
    patience: int = 45,
) -> GNNResult:
    device = torch.device("cpu")
    model = model.to(device)

    y_t = torch.tensor(y_np, dtype=torch.float32, device=device)
    train_idx = torch.tensor(np.where(train_mask)[0], dtype=torch.long, device=device)
    val_idx = torch.tensor(np.where(val_mask)[0], dtype=torch.long, device=device)

    pos_count = float(y_np[train_mask].sum())
    neg_count = float((y_np[train_mask] == 0).sum())
    pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_pr_auc": [],
        "val_roc_auc": [],
    }

    best_pr_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = forward_fn(model)
        loss = criterion(logits[train_idx], y_t[train_idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = forward_fn(model)
            val_loss = float(criterion(val_logits[val_idx], y_t[val_idx]).item())
            val_probs_np = torch.sigmoid(val_logits[val_idx]).cpu().numpy()
            val_y = y_np[val_mask]
            val_pr = float(average_precision_score(val_y, val_probs_np))
            val_roc = float(roc_auc_score(val_y, val_probs_np))

        history["epoch"].append(float(epoch))
        history["train_loss"].append(float(loss.item()))
        history["val_loss"].append(val_loss)
        history["val_pr_auc"].append(val_pr)
        history["val_roc_auc"].append(val_roc)

        if val_pr > best_pr_auc + 1e-5:
            best_pr_auc = val_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    train_time_s = float(time.perf_counter() - t0)
    model.load_state_dict(best_state)
    model.eval()

    # Measure full-graph inference latency (ms)
    with torch.no_grad():
        _ = forward_fn(model)
    t_inf = time.perf_counter()
    repeats = 25
    with torch.no_grad():
        for _ in range(repeats):
            all_logits = forward_fn(model)
    inf_ms = float((time.perf_counter() - t_inf) * 1000.0 / repeats)

    with torch.no_grad():
        all_probs = torch.sigmoid(all_logits).cpu().numpy().astype(np.float32)
        embeddings = encode_fn(model).cpu().numpy().astype(np.float32)

    num_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    return GNNResult(
        name=name,
        display_name=display_name,
        model=model,
        val_probs=all_probs[val_mask],
        test_probs=all_probs[test_mask],
        all_probs=all_probs,
        embeddings=embeddings,
        history=history,
        best_epoch=best_epoch,
        best_val_pr_auc=best_pr_auc,
        train_time_s=train_time_s,
        inference_latency_ms=inf_ms,
        num_params=num_params,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
    )


def train_gcn(
    dataset: SupplyChainDataset,
    hidden_dim: int = 64,
    dropout: float = 0.25,
    epochs: int = 240,
    lr: float = 4e-3,
    seed: int = 42,
) -> GNNResult:
    """Train the 2-layer PyTorch GCN model with early stopping on val PR-AUC."""
    _set_seed(seed)
    scaler, x_scaled = _fit_scaler(dataset.features, dataset.train_mask)
    a_gcn, _, _ = build_propagation_matrices(dataset)

    x_t = torch.tensor(x_scaled, dtype=torch.float32)
    adj_t = torch.tensor(a_gcn, dtype=torch.float32)
    model = GCNRiskNet(in_dim=x_scaled.shape[1], hidden_dim=hidden_dim, dropout=dropout)

    return _train_gnn_loop(
        name="pytorch_gcn",
        display_name="PyTorch GCN (2-Layer)",
        model=model,
        forward_fn=lambda m: m(x_t, adj_t),
        encode_fn=lambda m: m.encode(x_t, adj_t),
        y_np=dataset.labels,
        train_mask=dataset.train_mask,
        val_mask=dataset.val_mask,
        test_mask=dataset.test_mask,
        scaler=scaler,
        epochs=epochs,
        lr=lr,
    )


def train_graphsage(
    dataset: SupplyChainDataset,
    hidden_dim: int = 64,
    dropout: float = 0.25,
    epochs: int = 240,
    lr: float = 4e-3,
    seed: int = 42,
) -> GNNResult:
    """Train the 2-layer PyTorch GraphSAGE model with mean+max neighbor pooling."""
    _set_seed(seed)
    scaler, x_scaled = _fit_scaler(dataset.features, dataset.train_mask)
    _, a_up_norm, neighbors = build_propagation_matrices(dataset)

    x_t = torch.tensor(x_scaled, dtype=torch.float32)
    adj_up_t = torch.tensor(a_up_norm, dtype=torch.float32)
    neighbor_indices = [torch.tensor(nb, dtype=torch.long) for nb in neighbors]
    model = GraphSAGERiskNet(in_dim=x_scaled.shape[1], hidden_dim=hidden_dim, dropout=dropout)

    return _train_gnn_loop(
        name="pytorch_graphsage",
        display_name="PyTorch GraphSAGE (2-Layer)",
        model=model,
        forward_fn=lambda m: m(x_t, adj_up_t, neighbor_indices),
        encode_fn=lambda m: m.encode(x_t, adj_up_t, neighbor_indices),
        y_np=dataset.labels,
        train_mask=dataset.train_mask,
        val_mask=dataset.val_mask,
        test_mask=dataset.test_mask,
        scaler=scaler,
        epochs=epochs,
        lr=lr,
    )
