"""Deterministic multi-tier supply chain graph generator with cascading disruption risk."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

RAW_NODE_FEATURES: list[str] = [
    "tier_norm",
    "financial_health",
    "historical_delay_rate",
    "geo_political_risk",
    "weather_exposure",
    "capacity_utilization",
    "inventory_buffer_norm",
    "quality_defect_rate",
    "lead_time_norm",
    "audit_score",
    "unit_cost_index",
    "revenue_scale_log",
]

TIER_SPEC: list[tuple[int, str, int, list[str]]] = [
    (4, "Raw Supplier", 220, ["rare_earth", "silicon_wafer", "specialty_alloy", "polymer_resin"]),
    (
        3,
        "Component Manufacturer",
        200,
        ["pcb_assembly", "power_module", "precision_casing", "sensor_array"],
    ),
    (2, "Logistics Hub", 110, ["regional_dc", "bonded_hub", "cross_dock"]),
    (1, "OEM Plant", 70, ["final_assembly", "flagship_plant"]),
]

REGIONS: list[str] = ["APAC-East", "APAC-South", "EU-Central", "EU-South", "NA-Midwest", "LATAM"]
REGION_BASE_RISK: dict[str, float] = {
    "APAC-East": 0.52,
    "APAC-South": 0.58,
    "EU-Central": 0.24,
    "EU-South": 0.36,
    "NA-Midwest": 0.22,
    "LATAM": 0.46,
}


@dataclass
class SupplyChainDataset:
    """Container for the multi-tier supply chain graph, features, labels, and splits."""

    graph: nx.DiGraph
    node_df: pd.DataFrame
    edge_df: pd.DataFrame
    features: np.ndarray
    feature_names: list[str]
    labels: np.ndarray
    risk_scores_true: np.ndarray
    local_vulnerability: np.ndarray
    cascade_1hop: np.ndarray
    cascade_2hop: np.ndarray
    multi_hop_driven: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    seed: int

    @property
    def num_nodes(self) -> int:
        return int(self.features.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.graph.number_of_edges())

    def stats(self) -> dict[str, object]:
        tier_counts = self.node_df["tier"].value_counts().sort_index().to_dict()
        return {
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "num_raw_features": int(self.features.shape[1]),
            "positive_count": int(self.labels.sum()),
            "positive_rate": round(float(self.labels.mean()), 4),
            "multi_hop_driven_count": int(self.multi_hop_driven.sum()),
            "multi_hop_share_of_positives": round(
                float(self.multi_hop_driven.sum() / max(self.labels.sum(), 1)), 4
            ),
            "tier_counts": {f"tier_{int(k)}": int(v) for k, v in tier_counts.items()},
            "single_source_edges": int(self.edge_df["single_source"].sum()),
            "single_source_edge_rate": round(float(self.edge_df["single_source"].mean()), 4),
            "split_counts": {
                "train": int(self.train_mask.sum()),
                "val": int(self.val_mask.sum()),
                "test": int(self.test_mask.sum()),
            },
            "split_positive_rates": {
                "train": round(float(self.labels[self.train_mask].mean()), 4),
                "val": round(float(self.labels[self.val_mask].mean()), 4),
                "test": round(float(self.labels[self.test_mask].mean()), 4),
            },
            "seed": self.seed,
        }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def generate_supply_chain_graph(
    seed: int = 42,
    positive_quantile: float = 0.78,
) -> SupplyChainDataset:
    """Generate a deterministic 600-node, ~2,400-edge multi-tier supply chain graph.

    Edges are directed upstream -> downstream (Tier 4 -> Tier 3 -> Tier 2 -> Tier 1),
    with a small fraction of skip-tier links (e.g., Tier 4 -> Tier 2).
    Ground-truth high-risk labels combine local vulnerability with explicit 1-hop
    upstream propagation, 2-hop cascading exposure, and shared-hub contention.
    """
    rng = np.random.default_rng(seed)

    node_rows: list[dict[str, object]] = []
    tier_nodes: dict[int, list[int]] = {}
    node_id = 0

    # Inject a few correlated regional shock clusters so cascades are structurally rich
    region_probs = np.array([0.24, 0.16, 0.18, 0.12, 0.18, 0.12])
    shock_regions = {"APAC-East": 0.22, "APAC-South": 0.28, "LATAM": 0.15}

    for tier, tier_name, count, categories in TIER_SPEC:
        tier_nodes[tier] = []
        for idx in range(count):
            region = str(rng.choice(REGIONS, p=region_probs))
            category = str(rng.choice(categories))
            reg_base = REGION_BASE_RISK[region]
            shock_boost = shock_regions.get(region, 0.0) if rng.random() < 0.30 else 0.0

            financial_health = float(np.clip(rng.beta(4.2, 2.1) - 0.12 * shock_boost, 0.05, 0.99))
            geo_risk = float(np.clip(rng.normal(reg_base + 0.55 * shock_boost, 0.14), 0.03, 0.98))
            weather_exp = float(np.clip(rng.beta(2.2, 3.0) + 0.35 * shock_boost, 0.02, 0.98))
            hist_delay = float(
                np.clip(
                    0.08
                    + 0.32 * (1.0 - financial_health)
                    + 0.22 * geo_risk
                    + rng.normal(0.0, 0.09),
                    0.01,
                    0.96,
                )
            )
            cap_util = float(np.clip(rng.beta(3.4, 1.9) + 0.08 * (tier == 3), 0.15, 0.99))
            inv_buffer = float(np.clip(rng.beta(2.5, 2.5) + 0.08 * (tier == 1), 0.05, 0.98))
            quality_defect = float(
                np.clip(0.04 + 0.26 * (1.0 - financial_health) + rng.exponential(0.08), 0.01, 0.95)
            )
            base_lead = {4: 28.0, 3: 18.0, 2: 9.0, 1: 6.0}[tier]
            lead_days = float(
                np.clip(rng.normal(base_lead * (1.0 + 0.35 * geo_risk), 5.0), 2.0, 65.0)
            )
            audit_score = float(np.clip(rng.beta(4.0, 2.0) - 0.15 * quality_defect, 0.10, 0.99))
            unit_cost_index = float(np.clip(rng.normal(0.5 + 0.08 * (4 - tier), 0.18), 0.05, 0.98))
            revenue_scale_log = float(
                np.clip(rng.normal(0.38 + 0.15 * (4 - tier), 0.16), 0.05, 0.99)
            )

            node_rows.append(
                {
                    "node_id": node_id,
                    "name": f"T{tier}-{tier_name.split()[0].upper()}-{idx:03d}",
                    "tier": tier,
                    "tier_label": tier_name,
                    "category": category,
                    "region": region,
                    "tier_norm": float((4 - tier) / 3.0),
                    "financial_health": financial_health,
                    "historical_delay_rate": hist_delay,
                    "geo_political_risk": geo_risk,
                    "weather_exposure": weather_exp,
                    "capacity_utilization": cap_util,
                    "inventory_buffer_norm": inv_buffer,
                    "quality_defect_rate": quality_defect,
                    "lead_time_norm": float(np.clip(lead_days / 65.0, 0.0, 1.0)),
                    "lead_time_days": round(lead_days, 1),
                    "audit_score": audit_score,
                    "unit_cost_index": unit_cost_index,
                    "revenue_scale_log": revenue_scale_log,
                }
            )
            tier_nodes[tier].append(node_id)
            node_id += 1

    # Build directed upstream -> downstream edges (~2,400 edges total)
    # Create a few "bottleneck" suppliers in Tiers 4 and 3 to mimic real concentration risk
    t4_arr = np.array(tier_nodes[4])
    t3_arr = np.array(tier_nodes[3])
    t2_arr = np.array(tier_nodes[2])
    t1_arr = np.array(tier_nodes[1])

    t4_weights = rng.lognormal(mean=0.0, sigma=0.75, size=len(t4_arr))
    t4_weights /= t4_weights.sum()
    t3_weights = rng.lognormal(mean=0.0, sigma=0.70, size=len(t3_arr))
    t3_weights /= t3_weights.sum()
    t2_weights = rng.lognormal(mean=0.0, sigma=0.65, size=len(t2_arr))
    t2_weights /= t2_weights.sum()

    edge_pairs: list[tuple[int, int]] = []
    seen_edges: set[tuple[int, int]] = set()

    def _connect_downstream(
        downstream: np.ndarray,
        upstream_pool: np.ndarray,
        probs: np.ndarray,
        deg_choices: list[int],
        deg_probs: list[float],
    ) -> None:
        for dst in downstream:
            k = int(rng.choice(deg_choices, p=deg_probs))
            k = min(k, len(upstream_pool))
            chosen = rng.choice(upstream_pool, size=k, replace=False, p=probs)
            for src in chosen:
                pair = (int(src), int(dst))
                if pair not in seen_edges:
                    seen_edges.add(pair)
                    edge_pairs.append(pair)

    # Tier 4 -> Tier 3 (~940 edges)
    _connect_downstream(
        t3_arr, t4_arr, t4_weights, [1, 3, 4, 5, 6, 7], [0.10, 0.14, 0.22, 0.24, 0.18, 0.12]
    )
    # Tier 3 -> Tier 2 (~760 edges)
    _connect_downstream(
        t2_arr, t3_arr, t3_weights, [2, 5, 6, 7, 8, 9], [0.06, 0.16, 0.22, 0.24, 0.20, 0.12]
    )
    # Tier 2 -> Tier 1 (~490 edges)
    _connect_downstream(
        t1_arr, t2_arr, t2_weights, [1, 5, 6, 7, 8, 9], [0.08, 0.12, 0.20, 0.26, 0.20, 0.14]
    )
    # Skip-tier direct links: Tier 4 -> Tier 2 (~110 edges) & Tier 3 -> Tier 1 (~100 edges)
    for dst in t2_arr:
        src = int(rng.choice(t4_arr, p=t4_weights))
        if (src, int(dst)) not in seen_edges:
            seen_edges.add((src, int(dst)))
            edge_pairs.append((src, int(dst)))
    for dst in rng.choice(t1_arr, size=len(t1_arr), replace=False):
        srcs = rng.choice(t3_arr, size=rng.integers(1, 3), replace=False, p=t3_weights)
        for src in srcs:
            if (int(src), int(dst)) not in seen_edges:
                seen_edges.add((int(src), int(dst)))
                edge_pairs.append((int(src), int(dst)))

    # Assemble graph and normalized volume shares
    node_df = pd.DataFrame(node_rows)
    graph = nx.DiGraph()
    for row in node_rows:
        graph.add_node(int(row["node_id"]), **{k: v for k, v in row.items() if k != "node_id"})

    incoming_by_dst: dict[int, list[int]] = {}
    for src, dst in edge_pairs:
        incoming_by_dst.setdefault(dst, []).append(src)

    edge_rows: list[dict[str, object]] = []
    for dst, srcs in sorted(incoming_by_dst.items()):
        raw_shares = rng.dirichlet(np.ones(len(srcs)) * (0.9 if len(srcs) <= 3 else 1.5))
        # Occasionally induce high concentration on one supplier
        if len(srcs) >= 2 and rng.random() < 0.28:
            dom_idx = int(rng.integers(0, len(srcs)))
            raw_shares *= 0.25
            raw_shares[dom_idx] += 0.75
            raw_shares /= raw_shares.sum()

        dst_region = str(node_df.loc[dst, "region"])
        for src, vol in zip(srcs, raw_shares, strict=True):
            src_region = str(node_df.loc[src, "region"])
            cross_region = 1 if src_region != dst_region else 0
            src_lead = float(node_df.loc[src, "lead_time_days"])
            edge_lead = float(np.clip(src_lead + rng.normal(4.0 * cross_region, 2.5), 1.5, 75.0))
            transit_risk = float(
                np.clip(
                    0.18
                    + 0.30 * cross_region
                    + 0.25 * float(node_df.loc[src, "geo_political_risk"])
                    + rng.normal(0.0, 0.08),
                    0.02,
                    0.98,
                )
            )
            single_source = int(len(srcs) == 1 or vol >= 0.70)
            attrs = {
                "lead_time_days": round(edge_lead, 1),
                "volume_share": round(float(vol), 4),
                "single_source": single_source,
                "cross_region": cross_region,
                "transit_risk": round(transit_risk, 4),
            }
            graph.add_edge(src, dst, **attrs)
            edge_rows.append({"src": src, "dst": dst, **attrs})

    edge_df = pd.DataFrame(edge_rows)
    features = node_df[RAW_NODE_FEATURES].to_numpy(dtype=np.float32)

    # Construct ground-truth cascading disruption risk
    fin_stress = 1.0 - node_df["financial_health"].to_numpy(dtype=np.float32)
    delay = node_df["historical_delay_rate"].to_numpy(dtype=np.float32)
    geo = node_df["geo_political_risk"].to_numpy(dtype=np.float32)
    weather = node_df["weather_exposure"].to_numpy(dtype=np.float32)
    cap = node_df["capacity_utilization"].to_numpy(dtype=np.float32)
    inv_low = 1.0 - node_df["inventory_buffer_norm"].to_numpy(dtype=np.float32)
    defect = node_df["quality_defect_rate"].to_numpy(dtype=np.float32)

    local_raw = (
        0.24 * fin_stress
        + 0.20 * delay
        + 0.19 * geo
        + 0.14 * weather
        + 0.11 * cap
        + 0.08 * inv_low
        + 0.04 * defect
        + 0.14 * (geo * weather)
        + 0.10 * (cap * inv_low)
    )
    local_vuln = _minmax(local_raw)

    n = len(node_df)
    # Build upstream weighted propagation matrix W (row = downstream dst, col = upstream src)
    w_mat = np.zeros((n, n), dtype=np.float32)
    ss_boost = np.zeros((n, n), dtype=np.float32)
    for row in edge_rows:
        src = int(row["src"])
        dst = int(row["dst"])
        vol = float(row["volume_share"])
        ss = float(row["single_source"])
        tr = float(row["transit_risk"])
        w_mat[dst, src] = vol * (1.0 + 0.35 * tr)
        ss_boost[dst, src] = ss

    # Row-normalize mildly so raw Tier 4 nodes with no upstream keep 0 cascade
    row_sums = w_mat.sum(axis=1, keepdims=True)
    w_norm = np.divide(w_mat, np.maximum(row_sums, 1e-6))

    # 1-hop upstream disruption propagation (weighted mean + single-source max shock)
    upstream_mean = w_norm @ local_vuln
    upstream_ss_max = np.zeros(n, dtype=np.float32)
    for dst in range(n):
        preds = list(graph.predecessors(dst))
        if not preds:
            continue
        vals = [local_vuln[src] * (1.0 + 0.45 * ss_boost[dst, src]) for src in preds]
        upstream_ss_max[dst] = float(max(vals))
    cascade_1hop_raw = 0.52 * upstream_mean + 0.48 * np.clip(upstream_ss_max, 0.0, 1.35)
    cascade_1hop = _minmax(cascade_1hop_raw)

    # 2-hop upstream cascading exposure (indirect bottleneck risk!)
    w2 = w_norm @ w_norm
    two_hop_mean = w2 @ local_vuln
    two_hop_max = np.zeros(n, dtype=np.float32)
    for dst in range(n):
        second_hop = set()
        for mid in graph.predecessors(dst):
            second_hop.update(graph.predecessors(mid))
        if second_hop:
            two_hop_max[dst] = float(max(local_vuln[s] for s in second_hop))
    cascade_2hop = _minmax(0.55 * two_hop_mean + 0.45 * two_hop_max)

    # Shared-hub contention: downstream nodes sharing congested high-out-degree hubs
    out_deg = np.array([graph.out_degree(i) for i in range(n)], dtype=np.float32)
    hub_congestion = _minmax(out_deg) * (0.5 + 0.5 * cap)
    contention = _minmax(w_norm @ hub_congestion)

    # Combine with realistic noise; for Tier 4 (no upstream), scale local weight smoothly
    has_upstream = (row_sums.squeeze() > 0).astype(np.float32)
    risk_signal = np.where(
        has_upstream > 0.5,
        0.30 * local_vuln + 0.36 * cascade_1hop + 0.24 * cascade_2hop + 0.10 * contention,
        0.85 * local_vuln + 0.15 * hub_congestion,
    )
    noise = rng.normal(0.0, 0.045, size=n).astype(np.float32)
    risk_latent = risk_signal + noise
    threshold = float(np.quantile(risk_latent, positive_quantile))
    labels = (risk_latent >= threshold).astype(np.int64)
    risk_scores_true = _sigmoid((risk_latent - threshold) * 8.0).astype(np.float32)

    # Identify genuinely multi-hop-driven positives: low/moderate local vulnerability
    # (bottom 65% locally) yet classified high risk due to upstream cascading disruption.
    local_cutoff = float(np.quantile(local_vuln, 0.65))
    multi_hop_driven = ((labels == 1) & (local_vuln <= local_cutoff) & (has_upstream > 0.5)).astype(
        np.int64
    )

    node_df["local_vulnerability"] = np.round(local_vuln, 4)
    node_df["cascade_1hop"] = np.round(cascade_1hop, 4)
    node_df["cascade_2hop"] = np.round(cascade_2hop, 4)
    node_df["risk_score_true"] = np.round(risk_scores_true, 4)
    node_df["high_risk"] = labels
    node_df["multi_hop_driven"] = multi_hop_driven

    # Strict stratified node split: 60% train / 20% val / 20% test
    # Stratify jointly on (tier, label) when each stratum has enough samples;
    # otherwise fall back to label-only stratification.
    strat_key = node_df["tier"].astype(str) + "_" + node_df["high_risk"].astype(str)
    strat1 = strat_key if int(strat_key.value_counts().min()) >= 2 else node_df["high_risk"]
    indices = np.arange(n)

    splitter1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    train_idx, temp_idx = next(splitter1.split(indices, strat1))

    temp_strat = strat_key.iloc[temp_idx]
    strat2 = (
        temp_strat
        if int(temp_strat.value_counts().min()) >= 2
        else node_df["high_risk"].iloc[temp_idx]
    )
    splitter2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_rel, test_rel = next(splitter2.split(temp_idx, strat2))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    split_labels = np.where(train_mask, "train", np.where(val_mask, "val", "test"))
    node_df["split"] = split_labels

    return SupplyChainDataset(
        graph=graph,
        node_df=node_df,
        edge_df=edge_df,
        features=features,
        feature_names=list(RAW_NODE_FEATURES),
        labels=labels,
        risk_scores_true=risk_scores_true,
        local_vulnerability=local_vuln,
        cascade_1hop=cascade_1hop,
        cascade_2hop=cascade_2hop,
        multi_hop_driven=multi_hop_driven,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        seed=seed,
    )
