"""Label-free handcrafted graph features for the Graph-Enhanced Tabular baseline."""

from __future__ import annotations

import networkx as nx
import numpy as np

from graph_risk.data import SupplyChainDataset

GRAPH_FEATURE_NAMES: list[str] = [
    "in_degree_norm",
    "out_degree_norm",
    "pagerank",
    "betweenness_centrality",
    "clustering_undirected",
    "single_source_in_ratio",
    "upstream_max_volume_share",
    "mean_in_lead_time_norm",
    "up1_mean_fin_stress",
    "up1_max_fin_stress",
    "up1_mean_geo_risk",
    "up1_max_geo_risk",
    "up1_mean_weather_exp",
    "up1_mean_delay_rate",
    "up1_max_delay_rate",
    "up1_mean_cap_util",
]


def build_graph_enhanced_features(
    dataset: SupplyChainDataset,
) -> tuple[np.ndarray, list[str]]:
    """Compute strictly label-free topology and 1-hop upstream features.

    Zero target labels (`dataset.labels`) are read or aggregated here.
    """
    graph = dataset.graph
    n = dataset.num_nodes
    x_raw = dataset.features
    name_to_idx = {name: i for i, name in enumerate(dataset.feature_names)}

    fin_stress = 1.0 - x_raw[:, name_to_idx["financial_health"]]
    geo_risk = x_raw[:, name_to_idx["geo_political_risk"]]
    weather_exp = x_raw[:, name_to_idx["weather_exposure"]]
    delay_rate = x_raw[:, name_to_idx["historical_delay_rate"]]
    cap_util = x_raw[:, name_to_idx["capacity_utilization"]]

    in_deg = np.array([graph.in_degree(i) for i in range(n)], dtype=np.float32)
    out_deg = np.array([graph.out_degree(i) for i in range(n)], dtype=np.float32)
    in_deg_norm = in_deg / max(float(in_deg.max()), 1.0)
    out_deg_norm = out_deg / max(float(out_deg.max()), 1.0)

    pr_dict = nx.pagerank(graph, alpha=0.85, weight="volume_share")
    pagerank = np.array([pr_dict.get(i, 0.0) for i in range(n)], dtype=np.float32)

    bc_dict = nx.betweenness_centrality(graph, normalized=True)
    betweenness = np.array([bc_dict.get(i, 0.0) for i in range(n)], dtype=np.float32)

    undir = graph.to_undirected()
    cl_dict = nx.clustering(undir)
    clustering = np.array([cl_dict.get(i, 0.0) for i in range(n)], dtype=np.float32)

    gf = np.zeros((n, len(GRAPH_FEATURE_NAMES)), dtype=np.float32)
    gf[:, 0] = in_deg_norm
    gf[:, 1] = out_deg_norm
    gf[:, 2] = pagerank
    gf[:, 3] = betweenness
    gf[:, 4] = clustering

    for dst in range(n):
        preds = list(graph.predecessors(dst))
        if not preds:
            # No upstream suppliers -> zero out upstream risk aggregations
            continue

        vols = np.array([float(graph[src][dst]["volume_share"]) for src in preds], dtype=np.float32)
        vols = vols / max(float(vols.sum()), 1e-6)
        ss_flags = np.array(
            [float(graph[src][dst]["single_source"]) for src in preds], dtype=np.float32
        )
        leads = np.array(
            [float(graph[src][dst]["lead_time_days"]) / 75.0 for src in preds], dtype=np.float32
        )

        gf[dst, 5] = float(ss_flags.mean())
        gf[dst, 6] = float(vols.max())
        gf[dst, 7] = float(leads.mean())
        gf[dst, 8] = float(np.dot(vols, fin_stress[preds]))
        gf[dst, 9] = float(fin_stress[preds].max())
        gf[dst, 10] = float(np.dot(vols, geo_risk[preds]))
        gf[dst, 11] = float(geo_risk[preds].max())
        gf[dst, 12] = float(np.dot(vols, weather_exp[preds]))
        gf[dst, 13] = float(np.dot(vols, delay_rate[preds]))
        gf[dst, 14] = float(delay_rate[preds].max())
        gf[dst, 15] = float(np.dot(vols, cap_util[preds]))

    combined = np.concatenate([x_raw, gf], axis=1).astype(np.float32)
    combined_names = list(dataset.feature_names) + list(GRAPH_FEATURE_NAMES)
    return combined, combined_names
