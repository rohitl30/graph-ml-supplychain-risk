"""Publication-quality matplotlib visualizations saved to docs/assets/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from graph_risk.data import SupplyChainDataset

DEFAULT_CHARTS_DIR = Path("docs/assets")


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "axes.grid": True,
            "axes.axisbelow": True,
        }
    )


def plot_supply_chain_network(
    dataset: SupplyChainDataset,
    predicted_risk: np.ndarray,
    output_path: Path,
) -> Path:
    """Render a layered multi-tier supply chain topology highlighting predicted high-risk hubs."""
    _apply_clean_style()
    fig, ax = plt.subplots(figsize=(13.5, 7.2), dpi=180)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    ax.grid(False)

    rng = np.random.default_rng(7)
    node_df = dataset.node_df
    n = dataset.num_nodes

    # Layered horizontal coordinates: Tier 4 (left) -> Tier 1 (right)
    tier_x = {4: 0.0, 3: 1.0, 2: 2.0, 1: 3.0}
    pos: dict[int, tuple[float, float]] = {}
    for tier in [4, 3, 2, 1]:
        tier_ids = node_df.index[node_df["tier"] == tier].to_numpy()
        # Sort vertically by risk so high-risk clusters are visually clear
        order = np.argsort(predicted_risk[tier_ids])
        tier_ids = tier_ids[order]
        ys = np.linspace(0.06, 0.94, len(tier_ids))
        for idx, nid in enumerate(tier_ids):
            jitter_x = float(rng.uniform(-0.14, 0.14))
            jitter_y = float(rng.uniform(-0.008, 0.008))
            pos[int(nid)] = (tier_x[tier] + jitter_x, float(ys[idx]) + jitter_y)

    # Sample a readable subset of edges, prioritizing single-source & high-risk links
    high_risk_mask = predicted_risk >= np.quantile(predicted_risk, 0.78)
    for src, dst, attrs in dataset.graph.edges(data=True):
        is_ss = int(attrs.get("single_source", 0)) == 1
        both_risk = bool(high_risk_mask[src] and high_risk_mask[dst])
        if both_risk:
            ax.plot(
                [pos[src][0], pos[dst][0]],
                [pos[src][1], pos[dst][1]],
                color="#F97316",
                alpha=0.22,
                linewidth=0.85,
                zorder=1,
            )
        elif is_ss:
            ax.plot(
                [pos[src][0], pos[dst][0]],
                [pos[src][1], pos[dst][1]],
                color="#FACC15",
                alpha=0.11,
                linewidth=0.65,
                zorder=1,
            )
        elif rng.random() < 0.18:
            ax.plot(
                [pos[src][0], pos[dst][0]],
                [pos[src][1], pos[dst][1]],
                color="#64748B",
                alpha=0.07,
                linewidth=0.45,
                zorder=0,
            )

    out_deg = np.array([dataset.graph.out_degree(i) for i in range(n)], dtype=np.float32)
    sizes = 22.0 + 7.5 * np.sqrt(out_deg + 1.0)
    xs = np.array([pos[i][0] for i in range(n)])
    ys = np.array([pos[i][1] for i in range(n)])

    tier_markers = {4: "o", 3: "s", 2: "D", 1: "^"}
    cmap = plt.get_cmap("turbo")

    sc = None
    for tier, marker in tier_markers.items():
        mask = node_df["tier"].to_numpy() == tier
        sc = ax.scatter(
            xs[mask],
            ys[mask],
            c=predicted_risk[mask],
            cmap=cmap,
            vmin=0.05,
            vmax=0.95,
            s=sizes[mask] * (1.25 if tier <= 2 else 1.0),
            marker=marker,
            edgecolors="#0F172A",
            linewidths=0.45,
            alpha=0.94,
            zorder=3,
        )

    # Highlight top-12 highest-risk bottleneck hubs
    hub_score = predicted_risk * (0.5 + 0.5 * (out_deg / max(float(out_deg.max()), 1.0)))
    top_hubs = np.argsort(-hub_score)[:10]
    ax.scatter(
        xs[top_hubs],
        ys[top_hubs],
        s=sizes[top_hubs] * 1.9,
        facecolors="none",
        edgecolors="#F8FAFC",
        linewidths=1.35,
        zorder=4,
    )

    # Tier header labels
    tier_titles = {
        4: "Tier 4\nRaw Suppliers\n(n=220)",
        3: "Tier 3\nComponent Mfrs\n(n=200)",
        2: "Tier 2\nLogistics Hubs\n(n=110)",
        1: "Tier 1\nOEM Plants\n(n=70)",
    }
    for tier, label in tier_titles.items():
        ax.text(
            tier_x[tier],
            1.01,
            label,
            color="#E2E8F0",
            fontsize=10.5,
            fontweight="bold",
            ha="center",
            va="bottom",
        )

    cbar = fig.colorbar(sc, ax=ax, fraction=0.024, pad=0.02)
    cbar.set_label("GraphSAGE Predicted Disruption Risk", color="#E2E8F0", fontsize=10)
    cbar.ax.yaxis.set_tick_params(color="#CBD5E1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#CBD5E1", fontsize=8.5)
    cbar.outline.set_edgecolor("#475569")

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Tier 4 Raw Supplier",
            markerfacecolor="#94A3B8",
            markersize=7,
            linestyle="None",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            label="Tier 3 Component Mfr",
            markerfacecolor="#94A3B8",
            markersize=7,
            linestyle="None",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            label="Tier 2 Logistics Hub",
            markerfacecolor="#94A3B8",
            markersize=7,
            linestyle="None",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            label="Tier 1 OEM Plant",
            markerfacecolor="#94A3B8",
            markersize=8,
            linestyle="None",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Critical Risk Hub (top 10)",
            markerfacecolor="none",
            markeredgecolor="#F8FAFC",
            markersize=9,
            markeredgewidth=1.4,
            linestyle="None",
        ),
        Line2D([0], [0], color="#F97316", lw=1.6, alpha=0.8, label="Cascading High-Risk Edge"),
    ]
    ax.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=3,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#334155",
        labelcolor="#E2E8F0",
        fontsize=8.8,
    )

    ax.set_title(
        f"Multi-Tier Supply Chain Risk Topology ({dataset.num_nodes} Nodes, {dataset.num_edges:,} Directed Edges)",
        color="#F8FAFC",
        fontsize=13.5,
        fontweight="bold",
        pad=16,
    )
    ax.set_xlim(-0.32, 3.32)
    ax.set_ylim(0.0, 1.16)
    ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def plot_model_comparison(
    model_results: list[dict[str, object]],
    output_path: Path,
) -> Path:
    """Create grouped horizontal/vertical bar comparison across key evaluation metrics."""
    _apply_clean_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(13.2, 5.4), dpi=180, gridspec_kw={"width_ratios": [2.2, 1.0]}
    )

    names = [str(r["display_name"]) for r in model_results]
    metrics = [
        ("roc_auc", "ROC-AUC", "#2563EB"),
        ("pr_auc", "PR-AUC (Primary)", "#0EA5E9"),
        ("f1", "F1 Score", "#10B981"),
        ("recall_at_10pct", "Recall@10%", "#F59E0B"),
    ]

    x = np.arange(len(names))
    width = 0.19
    ax = axes[0]
    for i, (key, label, color) in enumerate(metrics):
        vals = [float(r[key]) for r in model_results]
        offset = (i - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#334155",
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=16, ha="right", fontsize=8.8, fontweight="medium")
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel("Score (Held-Out Test Set)", fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_title(
        "Classification & Top-10% Ranking KPIs",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.3,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right panel: Multi-Hop Disruption Recall (the key topology test!)
    ax2 = axes[1]
    mh_vals = [float(r["multi_hop_recall"]) for r in model_results]
    bar_colors = [
        "#94A3B8" if "Tabular" in n else ("#0EA5E9" if "LightGBM" in n else "#7C3AED")
        for n in names
    ]
    y_pos = np.arange(len(names))
    bars2 = ax2.barh(
        y_pos, mh_vals, color=bar_colors, height=0.58, edgecolor="white", linewidth=0.6
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.08)
    ax2.set_xlabel(
        "Recall on Cascading Positives", fontsize=9.5, fontweight="bold", color="#1E293B"
    )
    ax2.set_title(
        "Multi-Hop Disruption Recall", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10
    )
    for bar, v in zip(bars2, mh_vals, strict=True):
        ax2.text(
            v + 0.018,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.3f}",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1E293B",
        )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Supply Chain Disruption Risk: Tabular vs. Graph-Enhanced vs. PyTorch GNNs",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=1.01,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_gnn_training_curves(
    gnn_histories: dict[str, dict[str, list[float]]],
    output_path: Path,
) -> Path:
    """Plot train/val BCE loss and validation PR-AUC curves for GCN and GraphSAGE."""
    _apply_clean_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)

    style_map = {
        "pytorch_gcn": ("PyTorch GCN", "#2563EB"),
        "pytorch_graphsage": ("PyTorch GraphSAGE", "#7C3AED"),
    }

    ax_loss, ax_pr = axes
    for key, hist in gnn_histories.items():
        label, color = style_map.get(key, (key, "#0EA5E9"))
        epochs = hist["epoch"]
        ax_loss.plot(epochs, hist["train_loss"], color=color, linewidth=1.9, label=f"{label} Train")
        ax_loss.plot(
            epochs,
            hist["val_loss"],
            color=color,
            linewidth=1.7,
            linestyle="--",
            alpha=0.85,
            label=f"{label} Val",
        )

        pr_vals = hist["val_pr_auc"]
        ax_pr.plot(
            epochs, pr_vals, color=color, linewidth=2.0, label=f"{label} (best={max(pr_vals):.3f})"
        )
        best_idx = int(np.argmax(pr_vals))
        ax_pr.scatter(
            [epochs[best_idx]],
            [pr_vals[best_idx]],
            color=color,
            s=42,
            zorder=5,
            edgecolors="white",
            linewidths=0.8,
        )

    ax_loss.set_title(
        "Class-Weighted BCE Loss", fontsize=11.5, fontweight="bold", color="#0F172A", pad=8
    )
    ax_loss.set_xlabel("Epoch", fontsize=10, color="#1E293B")
    ax_loss.set_ylabel("Weighted BCE Loss", fontsize=10, color="#1E293B")
    ax_loss.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.3)
    ax_loss.spines["top"].set_visible(False)
    ax_loss.spines["right"].set_visible(False)

    ax_pr.set_title(
        "Validation PR-AUC (Early-Stopping Metric)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax_pr.set_xlabel("Epoch", fontsize=10, color="#1E293B")
    ax_pr.set_ylabel("Validation PR-AUC", fontsize=10, color="#1E293B")
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.legend(
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5, loc="lower right"
    )
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)

    fig.suptitle(
        "PyTorch GNN Training Dynamics (CPU)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_charts(
    dataset: SupplyChainDataset,
    predicted_risk: np.ndarray,
    benchmark_json_path: Path = Path("results/benchmark_results.json"),
    charts_dir: Path = DEFAULT_CHARTS_DIR,
) -> list[Path]:
    """Generate all three portfolio charts from measured benchmark outputs."""
    payload = json.loads(benchmark_json_path.read_text(encoding="utf-8"))
    p1 = plot_supply_chain_network(
        dataset=dataset,
        predicted_risk=predicted_risk,
        output_path=charts_dir / "supply_chain_network.png",
    )
    p2 = plot_model_comparison(
        model_results=payload["models"],
        output_path=charts_dir / "model_comparison.png",
    )
    p3 = plot_gnn_training_curves(
        gnn_histories=payload["gnn_histories"],
        output_path=charts_dir / "gnn_training_curves.png",
    )
    return [p1, p2, p3]
