# Multi-Tier Supply Chain Cascading Disruption Risk Prediction

Graph machine learning pipeline for predicting cascading supplier disruption risk across a 4-tier directed supply chain network (**Tier 4 Raw Suppliers -> Tier 3 Component Manufacturers -> Tier 2 Logistics Hubs -> Tier 1 OEM Plants**). Compares pure tabular baselines, a graph-enhanced gradient-boosted baseline, and pure-PyTorch 2-layer Graph Neural Networks (GCN and GraphSAGE), paired with a FastAPI serving layer and embedding-based alternate-supplier recommender.

![Multi-Tier Supply Chain Risk Topology](docs/assets/supply_chain_network.png)

## Problem & Motivation

In multi-tier manufacturing networks, a supplier can look healthy on its own local balance sheet and still fail because an upstream Tier 4 raw material vendor or Tier 3 component manufacturer experiences geopolitical, weather, or capacity disruption. Purely tabular models miss this upstream propagation unless topology and neighborhood signals are explicitly modeled.

This repository benchmarks:
1. **Tabular Baselines**: `LogReg (Tabular)` and `LightGBM (Tabular)` trained on 12 local node features.
2. **Graph-Enhanced Tabular**: `LightGBM + Graph Feat` trained on the 12 local features plus 16 strictly label-free topology and 1-hop upstream aggregation features (28 features total).
3. **Pure-PyTorch GNNs**: `PyTorch GCN (2-Layer)` and `PyTorch GraphSAGE (2-Layer)` performing directed upstream-to-downstream message passing with class-weighted BCE loss and early stopping on validation PR-AUC.

## KPIs & What We Measured

All models are evaluated on the held-out test split (`n = 120` nodes; `21.67%` positive rate; `9` multi-hop-driven positives where local vulnerability is in the bottom 65% but upstream cascades trigger high risk). Decision thresholds are tuned exclusively on the validation split (`n = 120`) to maximize F1.

| KPI | Definition | Why It Matters |
| --- | --- | --- |
| **PR-AUC (Primary)** | Area under the Precision-Recall curve | Primary ranking metric under class imbalance (`22.0%` positive rate) |
| **ROC-AUC** | Area under the Receiver Operating Characteristic curve | Threshold-free discrimination across all operating points |
| **F1 Score** | Harmonic mean of precision and recall at val-tuned threshold | Operational classification balance |
| **Precision@10% / Recall@10%** | Precision and recall in the top `k = 12` highest-risk nodes | Alert budget efficiency for procurement triage |
| **Brier Score** | Mean squared error of predicted probabilities | Probability calibration quality |
| **Multi-Hop Recall** | Recall on the `9` held-out test nodes driven by upstream cascades | Measures whether the model captures multi-hop propagation rather than only local risk |
| **Train Time & Inference Latency** | Wall-clock fit time (s) and test-set scoring latency (ms) on CPU | Deployment cost and serving trade-offs |

## Results & Comparative Analysis

Measured from [`results/benchmark_results.json`](results/benchmark_results.json) (`seed=42`, `600` nodes, `2,356` directed edges, `360 / 120 / 120` stratified train/val/test split):

| Model | Features | Graph | ROC-AUC | PR-AUC | F1 | P@10% | R@10% | Brier | Multi-Hop Recall | Train (s) | Inf (ms) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LogReg (Tabular)** | 12 | No | 0.8085 | 0.5093 | 0.5714 | 0.5833 | 0.2692 | 0.1735 | 0.6667 | 0.02 | 0.74 |
| **LightGBM (Tabular)** | 12 | No | 0.8650 | 0.6462 | 0.5789 | 0.6667 | 0.3077 | 0.1202 | 0.8889 | 0.08 | 5.90 |
| **LightGBM + Graph Feat** | 28 | Yes | **0.9288** | **0.7758** | **0.6957** | **0.8333** | **0.3846** | **0.0896** | **1.0000** | 0.09 | 5.50 |
| **PyTorch GCN (2-Layer)** | 12 | Yes | 0.8531 | 0.6386 | 0.6250 | 0.6667 | 0.3077 | 0.1368 | 0.6667 | 1.91 | 1.94 |
| **PyTorch GraphSAGE (2-Layer)** | 12 | Yes | 0.9116 | 0.7661 | 0.6667 | **0.8333** | **0.3846** | 0.1226 | 0.5556 | 13.45 | 49.44 |

![Model Comparison](docs/assets/model_comparison.png)

### Key Findings

- **Graph-enhanced GBDT is the strongest overall model on this 600-node graph**: `LightGBM + Graph Feat` achieves `0.7758` PR-AUC (`+0.1296` over `LightGBM (Tabular)`), `0.9288` ROC-AUC, `0.0896` Brier score, and `1.0000` recall on multi-hop-driven test positives, while training in `0.09s`.
- **GraphSAGE substantially outperforms GCN among end-to-end neural models**: `PyTorch GraphSAGE (2-Layer)` reaches `0.7661` PR-AUC and `0.9116` ROC-AUC (matching `LightGBM + Graph Feat` at `0.8333` Precision@10% and `0.3846` Recall@10%), compared to `0.6386` PR-AUC for `PyTorch GCN (2-Layer)`. Separating ego features from sampled neighbor aggregations prevents over-smoothing across tiers.
- **Training dynamics**: Both PyTorch GNNs show rising validation BCE loss after ~15–20 epochs on a 360-node training split, while validation PR-AUC peaks at epoch `24` (`0.6994`) for GraphSAGE and epoch `35` (`0.6121`) for GCN—validating the choice of PR-AUC early stopping over raw validation loss.

![PyTorch GNN Training Dynamics](docs/assets/gnn_training_curves.png)

## Engineering Decisions & Design Trade-offs

- **Directed upstream-to-downstream propagation**: Disruption flows from suppliers to OEMs (`src -> dst`). Both handcrafted 1-hop features and GNN message passing aggregate incoming upstream neighbors (`dst <- src`), weighted by `volume_share`, with a weak reverse signal for hub contention rather than symmetric undirected smoothing.
- **Strictly label-free graph features**: `build_graph_enhanced_features` computes centrality (`pagerank`, `betweenness_centrality`, `clustering_undirected`), structural exposure (`single_source_in_ratio`, `upstream_max_volume_share`), and 1-hop upstream risk-factor statistics (`financial_health`, `geo_political_risk`, `weather_exposure`, `historical_delay_rate`, `capacity_utilization`) without touching `dataset.labels`, preventing target leakage.
- **Pure-PyTorch GNNs vs. PyG/DGL**: Implementing `GCNRiskNet` (`14,401` parameters) and `GraphSAGERiskNet` (`19,969` parameters) directly in PyTorch avoids native CUDA/C++ extension wheel incompatibilities while keeping full control over inductive neighbor sampling, residual projections, and L2-normalized hidden embeddings.
- **Embedding-based alternate supplier recommender**: `recommend_alternatives` uses L2-normalized GraphSAGE hidden embeddings to find structurally similar, same-tier suppliers with lower predicted disruption risk, exposing actionable mitigation options via FastAPI (`/nodes/{node_id}/alternatives`).

## Limitations & Scope for Improvement

- **Synthetic benchmark graph**: The 600-node, 4-tier DAG is procedurally generated with parameterized cascade weights and Gaussian noise (`seed=42`). Real enterprise ERP/EDI graphs exhibit missing edges, dynamic lead-time distributions, and non-stationary seasonal shocks.
- **Small-sample variance on multi-hop slice**: Only `9` held-out test nodes are multi-hop-driven positives, so single-node flips shift `multi_hop_recall` by `11.1%` (explaining why `LightGBM + Graph Feat` scores `1.0000` while `GraphSAGE` scores `0.5556` despite nearly identical PR-AUC). Multi-seed evaluation would tighten confidence intervals.
- **Inductive scaling**: Full-graph propagation matrices (`N x N`) work cleanly at `N = 600`, whereas million-node supplier graphs would require mini-batch neighbor loaders (e.g., PyG `NeighborLoader`) and precomputed feature stores.
- **Calibration**: PyTorch GNNs trained with `pos_weight` BCE loss exhibit higher Brier scores (`0.1226`–`0.1368`) than `LightGBM + Graph Feat` (`0.0896`); post-hoc Platt scaling or isotonic calibration on the validation split would improve probability calibration.

## Quickstart

### 1. Install & Run Benchmark

```bash
python -m venv .venv
.\.venv\Scripts\activate  # or source .venv/bin/activate on Linux/macOS
pip install -e ".[dev]"

python scripts/run_benchmark.py
```

This trains all 5 models, writes `results/benchmark_results.json` and `results/benchmark_summary.csv`, saves serving artifacts to `results/artifacts/`, and generates charts in `docs/assets/`.

### 2. CLI & FastAPI Service

```bash
# Train via CLI entrypoint
graph-risk train --seed 42 --epochs 240

# Start FastAPI server
graph-risk serve --host 0.0.0.0 --port 8000
```

Available endpoints:
- `GET /health` — service status and loaded model keys
- `GET /nodes/{node_id}/risk` — predicted disruption risk, risk tier, and node metadata
- `GET /nodes/{node_id}/alternatives?top_k=5` — same-tier low-risk backup suppliers ranked by GraphSAGE embedding similarity
- `GET /metrics` — benchmark summary across all 5 models

### 3. Run Tests & Linting

```bash
pytest -v
ruff check src tests scripts
ruff format --check src tests scripts
```

## Project Structure

```text
graph-ml-supplychain-risk/
├── docs/assets/                # Generated topology, benchmark, and training curve PNGs
├── results/                    # benchmark_results.json, benchmark_summary.csv
├── scripts/
│   └── run_benchmark.py        # End-to-end train -> eval -> chart pipeline
├── src/graph_risk/
│   ├── api.py                  # FastAPI risk scoring & alternate-supplier endpoints
│   ├── artifacts.py            # ServingBundle persistence
│   ├── charts.py               # Matplotlib visualization generators
│   ├── cli.py                  # `graph-risk` CLI (train, eval, charts, serve)
│   ├── data.py                 # 4-tier DAG generator & stratified splitting
│   ├── evals.py                # PR-AUC, ROC-AUC, F1, P/R@10%, Brier, multi-hop recall
│   ├── features.py             # 16 label-free topology & 1-hop upstream features
│   └── models/
│       ├── gnn.py              # Pure-PyTorch GCN & GraphSAGE with PR-AUC early stopping
│       ├── recommender.py      # GraphSAGE-embedding backup supplier recommender
│       └── tabular.py          # LogReg & LightGBM baselines
├── tests/                      # API, data/feature, and model/eval unit tests
├── Dockerfile
└── pyproject.toml
```
