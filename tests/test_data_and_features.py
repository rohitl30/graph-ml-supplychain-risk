"""Tests for multi-tier supply chain graph generation and label-free features."""

from __future__ import annotations

import numpy as np

from graph_risk.data import generate_supply_chain_graph
from graph_risk.features import build_graph_enhanced_features


def test_graph_generation_is_deterministic_and_well_sized() -> None:
    ds1 = generate_supply_chain_graph(seed=42)
    ds2 = generate_supply_chain_graph(seed=42)

    assert ds1.num_nodes == 600
    assert 2100 <= ds1.num_edges <= 2700
    assert np.allclose(ds1.features, ds2.features)
    assert np.array_equal(ds1.labels, ds2.labels)
    assert np.array_equal(ds1.train_mask, ds2.train_mask)


def test_splits_are_disjoint_and_cover_all_nodes() -> None:
    ds = generate_supply_chain_graph(seed=42)
    assert not np.any(ds.train_mask & ds.val_mask)
    assert not np.any(ds.train_mask & ds.test_mask)
    assert not np.any(ds.val_mask & ds.test_mask)
    assert np.all(ds.train_mask | ds.val_mask | ds.test_mask)

    # Positive rates should stay balanced across splits
    rates = [
        float(ds.labels[ds.train_mask].mean()),
        float(ds.labels[ds.val_mask].mean()),
        float(ds.labels[ds.test_mask].mean()),
    ]
    assert max(rates) - min(rates) < 0.03


def test_multi_hop_driven_positives_exist() -> None:
    ds = generate_supply_chain_graph(seed=42)
    stats = ds.stats()
    assert stats["multi_hop_driven_count"] >= 20
    assert 0.15 <= stats["positive_rate"] <= 0.30


def test_graph_features_are_label_free_and_finite() -> None:
    ds = generate_supply_chain_graph(seed=42)
    x_graph_orig, names = build_graph_enhanced_features(ds)
    assert x_graph_orig.shape == (ds.num_nodes, len(names))
    assert np.all(np.isfinite(x_graph_orig))

    # Flip all target labels and ensure handcrafted graph features are 100% unchanged
    ds.labels[:] = 1 - ds.labels
    x_graph_flipped, _ = build_graph_enhanced_features(ds)
    assert np.allclose(x_graph_orig, x_graph_flipped)
